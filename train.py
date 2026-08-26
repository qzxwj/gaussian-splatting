#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import csv
import os
import time
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.pruning_executor import PruningExecutor
from utils.pruning_monitor import PruningMonitor, config_from_args as pruning_config_from_args
from utils.sps_computation import SPSComputer, sample_cameras
from utils.vcd_densification import compute_vcd_score
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def average_train_l1(cameras, gaussians, pipe, background, separate_sh, use_trained_exp):
    if not cameras:
        raise RuntimeError("RPS requires at least one training camera")
    total = 0.0
    with torch.no_grad():
        for camera in cameras:
            image = render(
                camera, gaussians, pipe, background,
                separate_sh=separate_sh, use_trained_exp=use_trained_exp,
            )["render"]
            gt = camera.original_image.to(device=image.device, dtype=image.dtype)
            if camera.alpha_mask is not None:
                mask = camera.alpha_mask.to(device=image.device, dtype=image.dtype)
                image = image * mask
                gt = gt * mask
            if use_trained_exp:
                image = image[..., image.shape[-1] // 2:]
                gt = gt[..., gt.shape[-1] // 2:]
            total += float(l1_loss(image, gt).item())
    return total / len(cameras)


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    checkpoint_pruning_state = None
    if checkpoint:
        checkpoint_data = torch.load(checkpoint)
        if len(checkpoint_data) == 3:
            model_params, first_iter, checkpoint_pruning_state = checkpoint_data
        else:
            model_params, first_iter = checkpoint_data
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    pruning_config = pruning_config_from_args(opt)
    from utils.grouping import GROUP_SCHEDULES
    if opt.group_schedule not in GROUP_SCHEDULES:
        choices = ", ".join(sorted(GROUP_SCHEDULES))
        raise ValueError(
            f"Unknown group schedule {opt.group_schedule!r}; expected one of: {choices}"
        )
    pruning_monitor = None
    pruning_executor = None
    sps_computer = None
    if pruning_config["rps"]["enabled"]:
        pruning_monitor = PruningMonitor(
            pruning_config,
            start_iteration=opt.densify_until_iter,
            total_iterations=opt.iterations,
        )
        pruning_monitor.load_state_dict(checkpoint_pruning_state)
        pruning_executor = PruningExecutor()
        sps_computer = SPSComputer(pruning_config)
        print(f"RPS configuration: {pruning_config}", flush=True)

    monitor_cameras = scene.getTrainCameras()
    if pruning_monitor is not None and pruning_config["rps"]["monitor_views"] > 0:
        monitor_cameras = sample_cameras(
            monitor_cameras, pruning_config["rps"]["monitor_views"]
        )

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    # When stderr is redirected (nohup/tee/IDE terminal), tqdm emits \r-separated
    # refreshes that bloat logs into giant single lines; disable it there and rely
    # on the periodic plain-text prints below instead.
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress", disable=not sys.stderr.isatty())
    first_iter += 1
    append_logs = first_iter > 1
    train_log_path = os.path.join(dataset.model_path, "train_log.csv")
    event_log_path = os.path.join(dataset.model_path, "pruning_events.csv")
    group_event_log_path = os.path.join(dataset.model_path, "grouping_events.csv")
    log_csv = open(train_log_path, "a" if append_logs else "w", newline="")
    log_writer = csv.DictWriter(log_csv, fieldnames=[
        "iteration", "loss", "l1_loss", "psnr", "num_gaussians",
        "n_sketchgs", "n_clusters", "rps_round", "n_pruned",
        "prune_ratio", "sps_threshold", "monitor_l1_before",
        "monitor_l1_after",
    ])
    if not append_logs or os.path.getsize(train_log_path) == 0:
        log_writer.writeheader()
        log_csv.flush()
    event_csv = open(event_log_path, "a" if append_logs else "w", newline="")
    event_fields = [
        "iteration", "round", "reason", "n_before", "n_after", "n_target",
        "n_pruned", "prune_ratio", "sps_threshold", "l1_before", "l1_after",
        "spatial_min", "spatial_max", "frequency_min", "frequency_max",
        "sps_min", "sps_max", "gradient_views", "elapsed_seconds",
    ]
    event_writer = csv.DictWriter(event_csv, fieldnames=event_fields)
    if not append_logs or os.path.getsize(event_log_path) == 0:
        event_writer.writeheader()
        event_csv.flush()
    group_event_csv = open(group_event_log_path, "a" if append_logs else "w", newline="")
    group_event_writer = csv.DictWriter(group_event_csv, fieldnames=[
        "iteration", "reason", "num_gaussians", "n_sketchgs", "n_patchgs",
        "n_clusters", "n_initial_clusters", "elapsed_seconds",
    ])
    if not append_logs or os.path.getsize(group_event_log_path) == 0:
        group_event_writer.writeheader()
        group_event_csv.flush()
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration % 1000 == 0:
                print("[ITER {}] Loss: {:.7f} Depth Loss: {:.7f}".format(iteration, ema_loss_for_log, ema_Ll1depth_for_log), flush=True)
            if iteration == opt.iterations:
                progress_bar.close()

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    vcd_score = None
                    if opt.vcd_densify:
                        vcd_score = compute_vcd_score(
                            gaussians,
                            scene.getTrainCameras(),
                            pipe,
                            background,
                            K=opt.vcd_k,
                            tau=opt.vcd_tau,
                            separate_sh=SPARSE_ADAM_AVAILABLE,
                            use_trained_exp=dataset.train_test_exp,
                        )
                    densify_stats = gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005, scene.cameras_extent,
                        size_threshold, radii,
                        vcd_score=vcd_score,
                        vcd_tau_d=opt.vcd_tau_d,
                    )
                    densify_msg = (
                        f"[ITER {iteration}] Densify: selected={densify_stats['n_selected']} "
                        f"clone={densify_stats['n_clone']} split={densify_stats['n_split']}"
                    )
                    if densify_stats.get("s_d_median") is not None:
                        densify_msg += (
                            f" s_d median={densify_stats['s_d_median']:.4f} "
                            f"max={densify_stats['s_d_max']:.4f}"
                        )
                    print(densify_msg, flush=True)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            pruning_row = {
                "rps_round": pruning_monitor.prune_rounds if pruning_monitor else 0,
                "n_pruned": 0,
                "prune_ratio": 0.0,
                "sps_threshold": "",
                "monitor_l1_before": "",
                "monitor_l1_after": "",
            }
            did_prune = False
            if pruning_monitor is not None and iteration >= opt.densify_until_iter:
                current_n = int(gaussians.get_xyz.shape[0])
                pruning_monitor.initialize(current_n)
                if pruning_monitor.should_check(iteration, current_n):
                    l1_before = average_train_l1(
                        monitor_cameras, gaussians, pipe, background,
                        SPARSE_ADAM_AVAILABLE, dataset.train_test_exp,
                    )
                    pruning_row["monitor_l1_before"] = f"{l1_before:.8f}"
                    should_prune, reason = pruning_monitor.should_prune(l1_before, iteration)
                    if should_prune:
                        event_start = time.time()
                        n_before = int(gaussians.get_xyz.shape[0])
                        target_n = pruning_monitor.next_target(n_before, iteration)
                        sps_scores, score_stats = sps_computer.compute(
                            gaussians, scene.getTrainCameras(), render, pipe, background,
                            separate_sh=SPARSE_ADAM_AVAILABLE,
                            use_trained_exp=dataset.train_test_exp,
                        )
                        prune_mask, threshold = pruning_executor.prepare_pruning(
                            sps_scores, target_n
                        )
                        n_pruned = pruning_executor.execute(gaussians, prune_mask)
                        did_prune = n_pruned > 0
                        l1_after = average_train_l1(
                            monitor_cameras, gaussians, pipe, background,
                            SPARSE_ADAM_AVAILABLE, dataset.train_test_exp,
                        )
                        pruning_monitor.record_prune(iteration, l1_after)
                        n_after = int(gaussians.get_xyz.shape[0])
                        prune_ratio = n_pruned / n_before
                        pruning_row.update(
                            rps_round=pruning_monitor.prune_rounds,
                            n_pruned=n_pruned,
                            prune_ratio=f"{prune_ratio:.8f}",
                            sps_threshold=f"{threshold:.10g}",
                            monitor_l1_after=f"{l1_after:.8f}",
                        )
                        event_writer.writerow({
                            "iteration": iteration,
                            "round": pruning_monitor.prune_rounds,
                            "reason": reason,
                            "n_before": n_before,
                            "n_after": n_after,
                            "n_target": pruning_monitor.n_target,
                            "n_pruned": n_pruned,
                            "prune_ratio": f"{prune_ratio:.8f}",
                            "sps_threshold": f"{threshold:.10g}",
                            "l1_before": f"{l1_before:.8f}",
                            "l1_after": f"{l1_after:.8f}",
                            "elapsed_seconds": f"{time.time() - event_start:.3f}",
                            **score_stats,
                        })
                        event_csv.flush()
                        print(
                            f"[ITER {iteration}] RPS round {pruning_monitor.prune_rounds}: "
                            f"{n_before} -> {n_after}, L1 {l1_before:.6f} -> "
                            f"{l1_after:.6f} ({reason})",
                            flush=True,
                        )

            from utils.grouping import grouping_event_reason
            group_reason = grouping_event_reason(
                opt.group_schedule,
                iteration,
                opt.iterations,
                opt.group_interval,
                did_prune,
            )
            if opt.group_enabled and group_reason is not None:
                from utils.grouping import config_from_args, group_size_stats, labels_are_consistent
                group_start = time.perf_counter()
                info = gaussians.reorganize_groups(config=config_from_args(opt), iteration=iteration)
                group_elapsed = time.perf_counter() - group_start
                n_pts = int(gaussians.get_xyz.shape[0])
                if not labels_are_consistent(gaussians.is_sketchgs, gaussians.cluster_id, n_pts):
                    raise RuntimeError(
                        f"[ITER {iteration}] grouping labels inconsistent "
                        f"(N={n_pts}, sketch={int(gaussians.is_sketchgs.sum())})")
                n_g, gmin, gmean, gmax = group_size_stats(gaussians.cluster_id)
                msg = (f"[ITER {iteration}] SketchGS: {int(gaussians.is_sketchgs.sum())} "
                       f"PatchGS: {info['n_patchgs']} clusters={n_g} "
                       f"size min/mean/max={gmin}/{gmean:.1f}/{gmax} N={n_pts} "
                       f"reason={group_reason} elapsed={group_elapsed:.3f}s")
                print(msg, flush=True)
                group_event_writer.writerow({
                    "iteration": iteration,
                    "reason": group_reason,
                    "num_gaussians": n_pts,
                    "n_sketchgs": int(gaussians.is_sketchgs.sum().item()),
                    "n_patchgs": info["n_patchgs"],
                    "n_clusters": n_g,
                    "n_initial_clusters": info["n_initial_clusters"],
                    "elapsed_seconds": f"{group_elapsed:.3f}",
                })
                group_event_csv.flush()

            # Save and evaluate after structural updates.
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                pruning_state = pruning_monitor.state_dict() if pruning_monitor else None
                torch.save((gaussians.capture(), iteration, pruning_state), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
            psnr_val = psnr(image, gt_image).mean().item()
            n_sketchgs = int(gaussians.is_sketchgs.sum().item())
            n_clusters = int((torch.unique(gaussians.cluster_id[gaussians.cluster_id >= 0])).numel())
            log_writer.writerow({
                "iteration": iteration,
                "loss": f"{loss.item():.8f}",
                "l1_loss": f"{Ll1.item():.8f}",
                "psnr": f"{psnr_val:.6f}",
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
                "n_sketchgs": n_sketchgs,
                "n_clusters": n_clusters,
                **pruning_row,
            })
            if iteration % 100 == 0:
                log_csv.flush()
    log_csv.close()
    event_csv.close()
    group_event_csv.close()

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
