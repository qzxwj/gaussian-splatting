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
import numpy as np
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
from utils.sps_computation import SPSComputer, SPSConfig
from utils.vcd_densification import compute_vcd_score
from utils.grouping import config_from_args as grouping_config_from_args
from utils.three_axis_densification import (
    ThreeAxisConfig,
    build_three_axis_decision,
    densification_grads,
    has_active_geometry_groups,
)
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

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        model_params, first_iter = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    grouping_config = grouping_config_from_args(opt)
    densify_sps_computer = None
    three_axis_config = None
    if opt.three_axis_densify:
        if opt.geometry_group_interval <= 0 or opt.three_axis_interval <= 0:
            raise ValueError("three-axis intervals must be positive")
        densify_sps_computer = SPSComputer(SPSConfig.from_args(opt))
        three_axis_config = ThreeAxisConfig.from_args(opt)
        three_axis_config.validate()
        print(
            f"Three-axis densification: regroup={opt.geometry_group_interval}, "
            f"policy={opt.three_axis_interval}, SPS views={opt.three_axis_sps_views}",
            flush=True,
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
    group_event_log_path = os.path.join(dataset.model_path, "geometry_grouping_events.csv")
    log_csv = open(train_log_path, "a" if append_logs else "w", newline="")
    log_writer = csv.DictWriter(log_csv, fieldnames=[
        "iteration", "loss", "l1_loss", "psnr", "num_gaussians",
    ])
    if not append_logs or os.path.getsize(train_log_path) == 0:
        log_writer.writeheader()
        log_csv.flush()
    group_event_csv = open(group_event_log_path, "a" if append_logs else "w", newline="")
    group_event_writer = csv.DictWriter(group_event_csv, fieldnames=[
        "iteration", "reason", "num_gaussians", "n_dbscan_clusters",
        "n_geometry_groups", "n_noise", "n_core", "eps_spatial",
        "elapsed_seconds",
    ])
    if not append_logs or os.path.getsize(group_event_log_path) == 0:
        group_event_writer.writeheader()
        group_event_csv.flush()
    three_axis_csv = None
    three_axis_writer = None
    latest_geometry_stats = {
        "n_dbscan_clusters": int(torch.unique(
            gaussians.geometry_group_id[gaussians.geometry_is_cluster]
        ).numel()),
        "n_geometry_groups": int(torch.unique(gaussians.geometry_group_id).numel()),
        "n_noise": int((~gaussians.geometry_is_cluster).sum().item()),
        "eps_spatial": 0.0,
    }
    three_axis_dump_dir = os.path.join(dataset.model_path, "three_axis_dumps")
    three_axis_fields = [
        "iteration", "n_gaussians", "regrouped", "n_dbscan_clusters",
        "n_geometry_groups", "n_noise", "eps_spatial", "n_active",
        "n_candidate_groups", "n_low_sps_groups", "n_budget_eligible_before",
        "n_budget_eligible_after", "n_budget_suppressed", "sps_low_threshold",
        "sps_views", "n_clone", "n_split", "n_selected", "vcd_seconds",
        "regroup_seconds", "sps_seconds", "policy_seconds", "total_seconds",
    ]
    if opt.three_axis_densify:
        three_axis_path = os.path.join(dataset.model_path, "three_axis_events.csv")
        three_axis_csv = open(three_axis_path, "a" if append_logs else "w", newline="")
        three_axis_writer = csv.DictWriter(three_axis_csv, fieldnames=three_axis_fields)
        if not append_logs or os.path.getsize(three_axis_path) == 0:
            three_axis_writer.writeheader()
            three_axis_csv.flush()

    def record_grouping_event(iteration_value, reason, info, elapsed):
        n_pts = int(gaussians.get_xyz.shape[0])
        print(
            f"[ITER {iteration_value}] Geometry DBSCAN: "
            f"clusters={info['n_dbscan_clusters']} noise={info['n_noise']} N={n_pts} "
            f"reason={reason} elapsed={elapsed:.3f}s",
            flush=True,
        )
        group_event_writer.writerow({
            "iteration": iteration_value,
            "reason": reason,
            "num_gaussians": n_pts,
            "n_dbscan_clusters": info["n_dbscan_clusters"],
            "n_geometry_groups": info["n_geometry_groups"],
            "n_noise": info["n_noise"],
            "n_core": info["n_core"],
            "eps_spatial": info["eps_spatial"],
            "elapsed_seconds": f"{elapsed:.3f}",
        })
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
                    densify_event_t0 = time.perf_counter()
                    vcd_seconds = 0.0
                    regroup_seconds = 0.0
                    sps_seconds = 0.0
                    policy_seconds = 0.0
                    regrouped = False
                    policy_mask = None
                    policy_stats = {}
                    sps_scores = None
                    grads_for_policy = None
                    three_axis_dump = None
                    policy_event = (
                        opt.three_axis_densify
                        and iteration >= opt.three_axis_start_iter
                        and iteration % opt.three_axis_interval == 0
                    )
                    vcd_t0 = time.perf_counter()
                    if opt.three_axis_densify:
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
                    vcd_seconds = time.perf_counter() - vcd_t0

                    if (
                        opt.three_axis_densify
                        and iteration >= opt.three_axis_start_iter
                        and iteration % opt.geometry_group_interval == 0
                    ):
                        regroup_t0 = time.perf_counter()
                        info = gaussians.regroup_geometry(config=grouping_config)
                        regroup_seconds = time.perf_counter() - regroup_t0
                        regrouped = True
                        latest_geometry_stats = info
                        record_grouping_event(
                            iteration, "three_axis_regroup", info, regroup_seconds
                        )

                    if policy_event:
                        if vcd_score is None:
                            raise RuntimeError("three-axis densification requires VCD scores")
                        grads_for_policy = densification_grads(gaussians)
                        can_gate = has_active_geometry_groups(
                            gaussians.geometry_group_id,
                            gaussians.geometry_is_cluster,
                            grads_for_policy,
                            vcd_score,
                            opt.densify_grad_threshold,
                            opt.vcd_tau_d,
                            opt.min_samples,
                        )
                        if can_gate:
                            sps_t0 = time.perf_counter()
                            sps_scores, sps_stats = densify_sps_computer.compute(
                                gaussians, scene.getTrainCameras(), render, pipe, background,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                use_trained_exp=dataset.train_test_exp,
                            )
                            sps_seconds = time.perf_counter() - sps_t0
                            policy_t0 = time.perf_counter()
                            decision = build_three_axis_decision(
                                gaussians.geometry_group_id,
                                gaussians.geometry_is_cluster,
                                grads_for_policy,
                                vcd_score,
                                sps_scores,
                                opt.densify_grad_threshold,
                                opt.vcd_tau_d,
                                three_axis_config,
                            )
                            policy_seconds = time.perf_counter() - policy_t0
                            policy_mask = decision.policy_mask
                            policy_stats = decision.stats
                            policy_stats["sps_views"] = sps_stats["gradient_views"]
                        else:
                            policy_stats = {
                                "n_active": int((
                                    torch.linalg.vector_norm(
                                        grads_for_policy.reshape(grads_for_policy.shape[0], -1),
                                        dim=1,
                                    ) >= opt.densify_grad_threshold
                                ).logical_and(vcd_score.reshape(-1) > opt.vcd_tau_d).sum().item()),
                                "n_candidate_groups": 0,
                                "n_low_sps_groups": 0,
                                "n_budget_eligible_before": 0,
                                "n_budget_eligible_after": 0,
                                "n_budget_suppressed": 0,
                                "sps_low_threshold": "",
                                "sps_views": 0,
                            }
                        if regrouped:
                            active_dump = (
                                torch.linalg.vector_norm(
                                    grads_for_policy.reshape(grads_for_policy.shape[0], -1),
                                    dim=1,
                                ) >= opt.densify_grad_threshold
                            ) & (vcd_score.reshape(-1) > opt.vcd_tau_d)
                            dump_policy = policy_mask
                            if dump_policy is None:
                                dump_policy = torch.ones_like(active_dump)
                            dump_sps = sps_scores
                            if dump_sps is None:
                                dump_sps = torch.empty(0, device=vcd_score.device)
                            three_axis_dump = {
                                "xyz": gaussians.get_xyz.detach().float().cpu().numpy(),
                                "geometry_group_id": gaussians.geometry_group_id.detach().cpu().numpy(),
                                "geometry_is_cluster": gaussians.geometry_is_cluster.detach().cpu().numpy(),
                                "vcd": vcd_score.detach().float().cpu().numpy(),
                                "sps": dump_sps.detach().float().cpu().numpy(),
                                "active": active_dump.detach().cpu().numpy(),
                                "policy_mask": dump_policy.detach().cpu().numpy(),
                            }
                    densify_stats = gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005, scene.cameras_extent,
                        size_threshold, radii,
                        vcd_score=vcd_score,
                        vcd_tau_d=opt.vcd_tau_d,
                        policy_mask=policy_mask,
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
                    if policy_event and three_axis_writer is not None:
                        event_row = {
                            "iteration": iteration,
                            "n_gaussians": int(vcd_score.shape[0]),
                            "regrouped": int(regrouped),
                            "n_dbscan_clusters": latest_geometry_stats.get("n_dbscan_clusters", 0),
                            "n_geometry_groups": latest_geometry_stats.get("n_geometry_groups", 0),
                            "n_noise": latest_geometry_stats.get("n_noise", 0),
                            "eps_spatial": latest_geometry_stats.get("eps_spatial", 0.0),
                            "n_clone": densify_stats["n_clone"],
                            "n_split": densify_stats["n_split"],
                            "n_selected": densify_stats["n_selected"],
                            "vcd_seconds": f"{vcd_seconds:.6f}",
                            "regroup_seconds": f"{regroup_seconds:.6f}",
                            "sps_seconds": f"{sps_seconds:.6f}",
                            "policy_seconds": f"{policy_seconds:.6f}",
                            "total_seconds": f"{time.perf_counter() - densify_event_t0:.6f}",
                            **policy_stats,
                        }
                        three_axis_writer.writerow({
                            field: event_row.get(field, "") for field in three_axis_fields
                        })
                        three_axis_csv.flush()
                        if three_axis_dump is not None:
                            os.makedirs(three_axis_dump_dir, exist_ok=True)
                            np.savez_compressed(
                                os.path.join(
                                    three_axis_dump_dir, f"iteration_{iteration}.npz"
                                ),
                                **three_axis_dump,
                            )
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

            if opt.three_axis_densify and iteration == opt.densify_until_iter:
                group_start = time.perf_counter()
                info = gaussians.regroup_geometry(config=grouping_config)
                group_elapsed = time.perf_counter() - group_start
                latest_geometry_stats = info
                record_grouping_event(
                    iteration, "three_axis_final_regroup", info, group_elapsed
                )

            # Save and evaluate after structural updates.
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
            psnr_val = psnr(image, gt_image).mean().item()
            log_writer.writerow({
                "iteration": iteration,
                "loss": f"{loss.item():.8f}",
                "l1_loss": f"{Ll1.item():.8f}",
                "psnr": f"{psnr_val:.6f}",
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
            })
            if iteration % 100 == 0:
                log_csv.flush()
    log_csv.close()
    group_event_csv.close()
    if three_axis_csv is not None:
        three_axis_csv.close()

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
