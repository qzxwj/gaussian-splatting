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
import json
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
from densification.spatio_spectral_importance import SpatioSpectralImportance, SpatioSpectralConfig
from densification.multiview_error import compute_multiview_error_score
from densification.spatial_grouping import config_from_args as grouping_config_from_args
from densification.multi_cue_budgeted_densification import (
    MultiCueBudgetConfig,
    build_densification_decision,
    densification_gradients,
    has_active_spatial_groups,
)
from compression.quantization import QuantizationConfig
from compression.scene_codec import SceneCodecConfig
from compression.training_schedule import (
    compression_qat_strength,
    compression_rate_weight,
    compression_training_stage,
    validate_compression_schedule,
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


def _nonfinite_tensor_names(named_tensors):
    failed = []
    for name, value in named_tensors:
        if torch.is_tensor(value) and not bool(torch.isfinite(value).all()):
            failed.append(name)
    return failed


def _optimizer_nonfinite_gradients(optimizers):
    failed = []
    for optimizer_name, optimizer in optimizers:
        if optimizer is None:
            continue
        for group_index, group in enumerate(optimizer.param_groups):
            group_name = group.get("name", str(group_index))
            for parameter_index, parameter in enumerate(group["params"]):
                if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                    failed.append(
                        "{}.{}.{}".format(
                            optimizer_name, group_name, parameter_index
                        )
                    )
    return failed


def _write_nonfinite_diagnostic(model_path, iteration, stage, failed):
    path = os.path.join(model_path, "nonfinite_iteration_{}.json".format(iteration))
    payload = {
        "iteration": int(iteration),
        "stage": stage,
        "failed": list(failed),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return path


def _save_checkpoint_with_metadata(gaussians, model_path, iteration, opt):
    checkpoint_path = os.path.join(model_path, "chkpnt{}.pth".format(iteration))
    torch.save({
        "format": "compressed_gaussian_checkpoint",
        "version": 1,
        "iteration": int(iteration),
        "training_state": gaussians.capture(),
    }, checkpoint_path)
    metadata = {
        "iteration": int(iteration),
        "next_iteration": int(iteration) + 1,
        "compression_stage": compression_training_stage(iteration, opt) if opt.compression_qat else "disabled",
        "compression_qat_from_iter": int(opt.compression_qat_from_iter),
        "compression_rate_from_iter": int(opt.compression_rate_from_iter),
        "compression_rate_warmup": int(opt.compression_rate_warmup),
        "compression_rate_update_interval": int(opt.compression_rate_update_interval),
        "compression_lambda_rate": float(opt.compression_lambda_rate),
        "compression_qat_warmup": int(opt.compression_qat_warmup),
        "compression_method": "causal_geometry_and_sh_residuals",
    }
    with open(checkpoint_path + ".json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    compression_layout_ready = False
    if checkpoint:
        checkpoint_state = torch.load(checkpoint)
        if (
            not isinstance(checkpoint_state, dict)
            or checkpoint_state.get("format") != "compressed_gaussian_checkpoint"
            or checkpoint_state.get("version") != 1
        ):
            raise ValueError("unsupported checkpoint schema")
        first_iter = int(checkpoint_state["iteration"])
        gaussians.restore(checkpoint_state["training_state"], opt)
        compression_layout_ready = gaussians.has_compression_layout()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    grouping_config = grouping_config_from_args(opt)
    densify_spatio_spectral_computer = None
    densification_config = None
    compression_quantization_config = None
    codec_probe_iterations = set()
    if getattr(opt, "compression_probe_iterations", "").strip():
        try:
            codec_probe_iterations = {
                int(value.strip())
                for value in opt.compression_probe_iterations.split(",")
                if value.strip()
            }
        except ValueError as error:
            raise ValueError(
                "--compression_probe_iterations must be comma-separated integers"
            ) from error
        if any(
            value <= opt.densify_until_iter or value >= opt.iterations
            for value in codec_probe_iterations
        ):
            raise ValueError(
                "codec probes must be after topology freeze and before --iterations"
            )
    if opt.compression_qat and not opt.multi_cue_densify:
        raise ValueError("--compression_qat requires --multi_cue_densify")
    if opt.compression_qat:
        if opt.optimizer_type != "default":
            raise ValueError("compression QAT requires --optimizer_type default")
        validate_compression_schedule(opt)
        if not (
            opt.compression_rate_from_iter
            <= opt.compression_freeze_codebooks_from_iter
            <= opt.compression_freeze_gates_from_iter
            <= opt.iterations
        ):
            raise ValueError(
                "compression freeze schedule must satisfy rate <= codebooks "
                "<= gates <= iterations"
            )
        if opt.compression_lambda_rate < 0:
            raise ValueError("invalid compression rate schedule")
        if opt.compression_rate_update_interval < 1:
            raise ValueError("--compression_rate_update_interval must be at least 1")
        if opt.compression_group_min_size < 1 or opt.compression_group_max_size < opt.compression_group_min_size:
            raise ValueError("invalid compression group bounds")
        if opt.appearance_vq_codebook_size < 2 or opt.appearance_vq_codebook_size > 256:
            raise ValueError("--appearance_vq_codebook_size must be in [2, 256]")
        if opt.appearance_context_lr <= 0 or opt.appearance_vq_loss_weight < 0:
            raise ValueError("invalid causal compression optimizer settings")
        compression_settings = SceneCodecConfig().values
        compression_quantization_config = QuantizationConfig(
            xyz_absolute_bits=compression_settings["xyz_bits"],
            xyz_residual_step=compression_settings["xyz_residual_step"],
            scale_step=compression_settings["scale_step"],
            rotation_step=compression_settings["rotation_step"],
            opacity_step=compression_settings["opacity_step"],
            feature_step=compression_settings["dc_step"],
            header_bytes=opt.compression_rate_header_bytes,
            rate_sample_size=opt.compression_rate_sample_size,
        )
        compression_quantization_config.validate()
        quantization_manifest = compression_quantization_config.as_dict()
        quantization_manifest.update({
            "geometry_model": "causal_geometry_residuals",
            "appearance_model": "causal_sh_residuals",
            "codec_group_min_size": opt.compression_group_min_size,
            "codec_group_max_size": opt.compression_group_max_size,
            "vq_codebook_size": opt.appearance_vq_codebook_size,
            "vq_loss_weight": opt.appearance_vq_loss_weight,
            "sh_rank": compression_settings["sh_rank"],
            "rvq_stages": compression_settings["rvq_stages"],
            "freeze_codebooks_from_iter": opt.compression_freeze_codebooks_from_iter,
            "freeze_gates_from_iter": opt.compression_freeze_gates_from_iter,
            "context_learning_rate": opt.appearance_context_lr,
            "learned_keep_gate": True,
            "densify_until_iter": opt.densify_until_iter,
            "qat_from_iter": opt.compression_qat_from_iter,
            "rate_from_iter": opt.compression_rate_from_iter,
            "rate_update_interval": opt.compression_rate_update_interval,
            "rate_warmup": opt.compression_rate_warmup,
            "lambda_rate": opt.compression_lambda_rate,
            "qat_warmup": opt.compression_qat_warmup,
            "rate_loss_from_iter": opt.compression_rate_from_iter,
        })
        with open(os.path.join(dataset.model_path, "compression_config.json"), "w", encoding="utf-8") as handle:
            json.dump(quantization_manifest, handle, indent=2, sort_keys=True)
    if opt.multi_cue_densify:
        policy_interval = int(opt.densification_policy_interval)
        if opt.spatial_group_interval <= 0 or opt.densification_interval <= 0 or policy_interval <= 0:
            raise ValueError("multi-cue intervals must be positive")
        if policy_interval % int(opt.densification_interval) != 0:
            raise ValueError(
                "densification_policy_interval must be a multiple of densification_interval"
            )
        densify_spatio_spectral_computer = SpatioSpectralImportance(SpatioSpectralConfig.from_args(opt))
        densification_config = MultiCueBudgetConfig.from_args(opt)
        densification_config.validate()
        print(
            f"Multi-cue densification: regroup={opt.spatial_group_interval}, "
            f"densify={opt.densification_interval}, policy={policy_interval}, "
            f"spatio-spectral importance views={opt.densification_spatio_spectral_views}",
            flush=True,
        )
    if opt.compression_qat and first_iter >= opt.densify_until_iter:
        if not gaussians.has_compression_layout():
            gaussians.build_compression_layout(
                opt.compression_group_min_size, opt.compression_group_max_size
            )
        compression_layout_ready = True
        if gaussians.appearance_model is None:
            gaussians.initialize_causal_sh_residuals(
                opt.appearance_vq_codebook_size,
                opt.compression_rate_sample_size,
            )
        gaussians.attach_appearance_optimizer(opt.appearance_context_lr)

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
        "effective_gaussians", "sh_active_fraction",
        "active_leaf_groups", "active_supergroups", "group_pruned_gaussians",
        "compression_stage", "rate_bpg", "rate_lambda",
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
    densification_csv = None
    densification_writer = None
    latest_geometry_stats = {
        "n_dbscan_clusters": int(torch.unique(
            gaussians.spatial_group_id[gaussians.spatial_is_cluster]
        ).numel()),
        "n_geometry_groups": int(torch.unique(gaussians.spatial_group_id).numel()),
        "n_noise": int((~gaussians.spatial_is_cluster).sum().item()),
        "eps_spatial": 0.0,
    }
    densification_dump_dir = os.path.join(dataset.model_path, "densification_dumps")
    densification_fields = [
        "iteration", "n_gaussians", "regrouped", "n_dbscan_clusters",
        "n_geometry_groups", "n_noise", "eps_spatial", "n_active",
        "n_candidate_groups", "n_low_spatio_spectral_groups", "n_budget_eligible_before",
        "n_budget_eligible_after", "n_budget_suppressed", "spatio_spectral_low_threshold",
        "spatio_spectral_views", "n_clone", "n_split", "n_selected", "multiview_error_seconds",
        "regroup_seconds", "spatio_spectral_seconds", "policy_seconds", "total_seconds",
    ]
    if opt.multi_cue_densify:
        densification_path = os.path.join(dataset.model_path, "densification_events.csv")
        densification_csv = open(densification_path, "a" if append_logs else "w", newline="")
        densification_writer = csv.DictWriter(densification_csv, fieldnames=densification_fields)
        if not append_logs or os.path.getsize(densification_path) == 0:
            densification_writer.writeheader()
            densification_csv.flush()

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

        compression_stage = compression_training_stage(iteration, opt) if opt.compression_qat else "disabled"
        if opt.compression_qat and gaussians.appearance_model is not None:
            gaussians.appearance_model.apply_freeze_schedule(
                iteration, opt.compression_freeze_codebooks_from_iter,
                opt.compression_freeze_gates_from_iter,
            )
        qat_active = (
            opt.compression_qat and compression_layout_ready and iteration >= opt.compression_qat_from_iter
        )
        rate_active = qat_active and iteration >= opt.compression_rate_from_iter
        rate_model_update = (
            rate_active
            and (
                (iteration - opt.compression_rate_from_iter)
                % int(opt.compression_rate_update_interval)
            ) == 0
        )
        qat_strength = compression_qat_strength(iteration, opt) if qat_active else 0.0
        rate_bpg = torch.zeros((), device=gaussians._xyz.device)
        rate_weight = 0.0
        effective_gaussians = gaussians._xyz.new_tensor(float(gaussians._xyz.shape[0]))
        sh_active_fraction = gaussians._xyz.new_tensor(1.0)
        active_leaf_groups = gaussians._xyz.new_zeros(())
        active_supergroups = gaussians._xyz.new_zeros(())
        group_pruned_gaussians = gaussians._xyz.new_zeros(())
        if qat_active:
            rate_stats = gaussians.enable_compression_proxy(
                compression_quantization_config, estimate_rate=rate_model_update,
                quantization_strength=qat_strength,
                update_index=(iteration - opt.compression_qat_from_iter) % 10 == 0,
            )
            rate_bpg = rate_stats["bits_per_gaussian"]
            rate_weight = compression_rate_weight(iteration, opt) if rate_active else 0.0
            # Lazy regularization: an entropy-gradient update every K
            # iterations, scaled by K, preserves the expected rate weight.
            rate_weight = (
                rate_weight * float(opt.compression_rate_update_interval)
                if rate_model_update else 0.0
            )
            failed = _nonfinite_tensor_names(
                [("qat_proxy." + name, value) for name, value in gaussians._compression_proxy.items()]
                + ([
                    ("rate.bits", rate_stats["bits"]),
                    ("rate.bits_per_gaussian", rate_bpg),
                ] if rate_active else [])
            )
            if failed:
                diagnostic = _write_nonfinite_diagnostic(
                    dataset.model_path, iteration, compression_stage, failed
                )
                gaussians.clear_compression_proxy()
                raise FloatingPointError(
                    "non-finite QAT state; diagnostic written to {}".format(diagnostic)
                )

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
        photometric_loss = loss
        if qat_active:
            if rate_active:
                loss = loss + rate_weight * rate_bpg
            loss = loss + opt.appearance_vq_loss_weight * gaussians.appearance_aux_loss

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

        failed = _nonfinite_tensor_names([
            ("render", image), ("l1", Ll1), ("loss", loss),
            ("appearance_aux_loss", gaussians.appearance_aux_loss),
        ])
        if failed:
            diagnostic = _write_nonfinite_diagnostic(
                dataset.model_path, iteration, compression_stage, failed
            )
            gaussians.clear_compression_proxy()
            raise FloatingPointError(
                "non-finite forward state; diagnostic written to {}".format(diagnostic)
            )
        try:
            loss.backward()
        finally:
            # The proxy graph is valid for one render only; master parameters
            # receive its STE gradients and remain owned by the normal optimizer.
            gaussians.clear_compression_proxy()
        failed = _optimizer_nonfinite_gradients([
            ("gaussians", gaussians.optimizer),
            ("exposure", gaussians.exposure_optimizer),
        ])
        if failed:
            gaussians.optimizer.zero_grad(set_to_none=True)
            gaussians.exposure_optimizer.zero_grad(set_to_none=True)
            diagnostic = _write_nonfinite_diagnostic(
                dataset.model_path, iteration, compression_stage, failed
            )
            raise FloatingPointError(
                "non-finite gradients; optimizer step skipped; diagnostic written to {}".format(
                    diagnostic
                )
            )

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration % 1000 == 0:
                print(
                    "[ITER {}] Loss: {:.7f} Depth Loss: {:.7f} Rate: {:.3f} bpg lambda={:.3g}".format(
                        iteration, ema_loss_for_log, ema_Ll1depth_for_log,
                        float(rate_bpg.detach().item()), rate_weight,
                    ),
                    flush=True,
                )
            if iteration == opt.iterations:
                progress_bar.close()

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    multiview_error_score = None
                    densify_event_t0 = time.perf_counter()
                    multiview_error_seconds = 0.0
                    regroup_seconds = 0.0
                    spatio_spectral_seconds = 0.0
                    policy_seconds = 0.0
                    regrouped = False
                    policy_mask = None
                    policy_stats = {}
                    spatio_spectral_scores = None
                    grads_for_policy = None
                    densification_dump = None
                    policy_event = (
                        opt.multi_cue_densify
                        and iteration >= opt.densification_start_iter
                        and iteration % int(opt.densification_policy_interval) == 0
                    )
                    multiview_t0 = time.perf_counter()
                    if policy_event:
                        multiview_error_score = compute_multiview_error_score(
                            gaussians,
                            scene.getTrainCameras(),
                            pipe,
                            background,
                            K=opt.multiview_error_views,
                            tau=opt.multiview_error_threshold,
                            separate_sh=SPARSE_ADAM_AVAILABLE,
                            use_trained_exp=dataset.train_test_exp,
                        )
                    multiview_error_seconds = time.perf_counter() - multiview_t0

                    if (
                        opt.multi_cue_densify
                        and iteration >= opt.densification_start_iter
                        and iteration % opt.spatial_group_interval == 0
                    ):
                        regroup_t0 = time.perf_counter()
                        info = gaussians.update_spatial_groups(config=grouping_config)
                        regroup_seconds = time.perf_counter() - regroup_t0
                        regrouped = True
                        latest_geometry_stats = info
                        record_grouping_event(
                            iteration, "densification_regroup", info, regroup_seconds
                        )

                    if policy_event:
                        if multiview_error_score is None:
                            raise RuntimeError("multi-cue densification requires VCD scores")
                        grads_for_policy = densification_gradients(gaussians)
                        can_gate = has_active_spatial_groups(
                            gaussians.spatial_group_id,
                            gaussians.spatial_is_cluster,
                            grads_for_policy,
                            multiview_error_score,
                            opt.densify_grad_threshold,
                            opt.multiview_error_score_threshold,
                            opt.min_samples,
                        )
                        if can_gate:
                            spatio_spectral_t0 = time.perf_counter()
                            spatio_spectral_scores, spatio_spectral_stats = densify_spatio_spectral_computer.compute(
                                gaussians, scene.getTrainCameras(), render, pipe, background,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                use_trained_exp=dataset.train_test_exp,
                            )
                            spatio_spectral_seconds = time.perf_counter() - spatio_spectral_t0
                            policy_t0 = time.perf_counter()
                            decision = build_densification_decision(
                                gaussians.spatial_group_id,
                                gaussians.spatial_is_cluster,
                                grads_for_policy,
                                multiview_error_score,
                                spatio_spectral_scores,
                                opt.densify_grad_threshold,
                                opt.multiview_error_score_threshold,
                                densification_config,
                            )
                            policy_seconds = time.perf_counter() - policy_t0
                            policy_mask = decision.policy_mask
                            policy_stats = decision.stats
                            policy_stats["spatio_spectral_views"] = spatio_spectral_stats["gradient_views"]
                        else:
                            policy_stats = {
                                "n_active": int((
                                    torch.linalg.vector_norm(
                                        grads_for_policy.reshape(grads_for_policy.shape[0], -1),
                                        dim=1,
                                    ) >= opt.densify_grad_threshold
                                ).logical_and(multiview_error_score.reshape(-1) > opt.multiview_error_score_threshold).sum().item()),
                                "n_candidate_groups": 0,
                                "n_low_spatio_spectral_groups": 0,
                                "n_budget_eligible_before": 0,
                                "n_budget_eligible_after": 0,
                                "n_budget_suppressed": 0,
                                "spatio_spectral_low_threshold": "",
                                "spatio_spectral_views": 0,
                            }
                        if regrouped:
                            active_dump = (
                                torch.linalg.vector_norm(
                                    grads_for_policy.reshape(grads_for_policy.shape[0], -1),
                                    dim=1,
                                ) >= opt.densify_grad_threshold
                            ) & (multiview_error_score.reshape(-1) > opt.multiview_error_score_threshold)
                            dump_policy = policy_mask
                            if dump_policy is None:
                                dump_policy = torch.ones_like(active_dump)
                            spatio_spectral_dump = spatio_spectral_scores
                            if spatio_spectral_dump is None:
                                spatio_spectral_dump = torch.empty(0, device=multiview_error_score.device)
                            densification_dump = {
                                "xyz": gaussians.get_xyz.detach().float().cpu().numpy(),
                                "spatial_group_id": gaussians.spatial_group_id.detach().cpu().numpy(),
                                "spatial_is_cluster": gaussians.spatial_is_cluster.detach().cpu().numpy(),
                                "multiview_error": multiview_error_score.detach().float().cpu().numpy(),
                                "spatio_spectral_importance": spatio_spectral_dump.detach().float().cpu().numpy(),
                                "active": active_dump.detach().cpu().numpy(),
                                "policy_mask": dump_policy.detach().cpu().numpy(),
                            }
                    densify_stats = gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005, scene.cameras_extent,
                        size_threshold, radii,
                        multiview_error_score=multiview_error_score,
                        multiview_error_score_threshold=opt.multiview_error_score_threshold,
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
                    if policy_event and densification_writer is not None:
                        event_row = {
                            "iteration": iteration,
                            "n_gaussians": int(multiview_error_score.shape[0]),
                            "regrouped": int(regrouped),
                            "n_dbscan_clusters": latest_geometry_stats.get("n_dbscan_clusters", 0),
                            "n_geometry_groups": latest_geometry_stats.get("n_geometry_groups", 0),
                            "n_noise": latest_geometry_stats.get("n_noise", 0),
                            "eps_spatial": latest_geometry_stats.get("eps_spatial", 0.0),
                            "n_clone": densify_stats["n_clone"],
                            "n_split": densify_stats["n_split"],
                            "n_selected": densify_stats["n_selected"],
                            "multiview_error_seconds": f"{multiview_error_seconds:.6f}",
                            "regroup_seconds": f"{regroup_seconds:.6f}",
                            "spatio_spectral_seconds": f"{spatio_spectral_seconds:.6f}",
                            "policy_seconds": f"{policy_seconds:.6f}",
                            "total_seconds": f"{time.perf_counter() - densify_event_t0:.6f}",
                            **policy_stats,
                        }
                        densification_writer.writerow({
                            field: event_row.get(field, "") for field in densification_fields
                        })
                        densification_csv.flush()
                        if densification_dump is not None:
                            os.makedirs(densification_dump_dir, exist_ok=True)
                            np.savez_compressed(
                                os.path.join(
                                    densification_dump_dir, f"iteration_{iteration}.npz"
                                ),
                                **densification_dump,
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

            if opt.multi_cue_densify and iteration == opt.densify_until_iter:
                group_start = time.perf_counter()
                info = gaussians.update_spatial_groups(config=grouping_config)
                if opt.compression_qat:
                    compression_layout_info = gaussians.build_compression_layout(
                        opt.compression_group_min_size,
                        opt.compression_group_max_size,
                    )
                    compression_layout_ready = True
                    appearance_info = gaussians.initialize_causal_sh_residuals(
                        opt.appearance_vq_codebook_size,
                        opt.compression_rate_sample_size,
                    )
                    gaussians.attach_appearance_optimizer(opt.appearance_context_lr)
                    print(
                        "[ITER {}] Causal compression: roots={} representatives={} SH-rank={} RVQ-stages={}".format(
                            iteration, appearance_info["n_roots"],
                            appearance_info["n_representatives"], appearance_info["sh_rank"],
                            appearance_info["rvq_stages"],
                        ),
                        flush=True,
                    )
                    print(
                        "[ITER {}] Frozen compression layout: groups={} representatives={}".format(
                            iteration, compression_layout_info["n_groups"], compression_layout_info["n_representatives"]
                        ),
                        flush=True,
                    )
                group_elapsed = time.perf_counter() - group_start
                latest_geometry_stats = info
                record_grouping_event(
                    iteration, "densification_final_regroup", info, group_elapsed
                )

            # Save and evaluate after structural updates.
            # The last in-loop test would still be the STE proxy; official
            # --compression_qat numbers come from the decoded bitstream after training.
            skip_final_proxy_report = (
                opt.compression_qat
                and iteration == opt.iterations
                and not getattr(opt, "skip_codec", False)
            )
            report_with_qat = (
                qat_active and iteration in testing_iterations and not skip_final_proxy_report
            )
            if report_with_qat:
                gaussians.enable_compression_proxy(
                    compression_quantization_config, estimate_rate=False
                )
            try:
                if skip_final_proxy_report:
                    print(
                        "\n[ITER {}] Skipping in-loop test; official metrics use the decoded bitstream.".format(
                            iteration
                        ),
                        flush=True,
                    )
                else:
                    training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            finally:
                if report_with_qat:
                    gaussians.clear_compression_proxy()
            if iteration in saving_iterations or iteration in codec_probe_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                if opt.compression_qat:
                    gaussians.save_compression_state(scene.model_path)

            if iteration in codec_probe_iterations:
                if not opt.compression_qat:
                    raise ValueError(
                        "in-training codec probes require compression QAT"
                    )
                from compress import encode_model
                probe_path = os.path.join(
                    scene.model_path, "bitstreams",
                    "probe_{:06d}.crgs".format(iteration),
                )
                print(
                    "[ITER {}] Writing real CRGS1 rate probe to {}".format(
                        iteration, probe_path
                    ), flush=True,
                )
                probe = encode_model(
                    scene.model_path, probe_path, iteration=iteration,
                )
                probe_summary = {
                    "iteration": int(iteration),
                    "bitstream_path": probe_path,
                    "bitstream_bytes": int(probe["bitstream_bytes"]),
                    "bits_per_gaussian": float(probe["bits_per_gaussian"]),
                    "n_gaussians": int(probe["n_gaussians"]),
                    "geometry_model": probe.get("geometry_model"),
                    "appearance_model": probe.get("appearance_model"),
                    "component_bytes": probe.get("component_bytes", {}),
                }
                probe_json = os.path.join(
                    scene.model_path, "bitstreams",
                    "probe_{:06d}.json".format(iteration),
                )
                with open(probe_json, "w", encoding="utf-8") as handle:
                    json.dump(probe_summary, handle, indent=2, sort_keys=True)
                print(
                    "[ITER {}] Real rate probe: {} bytes ({:.3f} MiB)".format(
                        iteration, probe_summary["bitstream_bytes"],
                        probe_summary["bitstream_bytes"] / (1024.0 * 1024.0),
                    ), flush=True,
                )

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                _save_checkpoint_with_metadata(
                    gaussians, scene.model_path, iteration, opt
                )
            psnr_val = psnr(image, gt_image).mean().item()
            log_writer.writerow({
                "iteration": iteration,
                "loss": f"{loss.item():.8f}",
                "l1_loss": f"{Ll1.item():.8f}",
                "psnr": f"{psnr_val:.6f}",
                "num_gaussians": int(gaussians.get_xyz.shape[0]),
                "effective_gaussians": f"{float(effective_gaussians.item()):.3f}",
                "sh_active_fraction": f"{float(sh_active_fraction.item()):.6f}",
                "active_leaf_groups": f"{float(active_leaf_groups.item()):.3f}",
                "active_supergroups": f"{float(active_supergroups.item()):.3f}",
                "group_pruned_gaussians": f"{float(group_pruned_gaussians.item()):.3f}",
                "compression_stage": compression_stage,
                "rate_bpg": f"{float(rate_bpg.detach().item()):.6f}" if rate_active else "",
                "rate_lambda": f"{rate_weight:.8g}" if rate_active else "",
            })
            if iteration % 100 == 0:
                log_csv.flush()
    log_csv.close()
    group_event_csv.close()
    if densification_csv is not None:
        densification_csv.close()
    if opt.compression_qat and not getattr(opt, "skip_codec", False):
        evaluate_compressed_scene(dataset, opt, pipe, scene, gaussians, background)

def _read_decoded_metrics(model_path, iteration):
    results_path = os.path.join(model_path, "results.json")
    if not os.path.isfile(results_path):
        return {}
    with open(results_path, "r", encoding="utf-8") as handle:
        results = json.load(handle)
    block = results.get("ours_{}".format(iteration))
    if block is None:
        ours = [results[key] for key in sorted(results) if str(key).startswith("ours_")]
        block = ours[-1] if ours else None
    if not isinstance(block, dict):
        return {}
    return {key: block[key] for key in ("PSNR", "SSIM", "LPIPS") if key in block}


def _measure_hac_test_fps(views, gaussians, pipe, background, train_test_exp, separate_sh, warmup=5):
    """HAC protocol: cuda.synchronize, skip first 5 views, average the rest. No image I/O."""
    if views is None or len(views) <= warmup:
        print(
            "[CODEC] Skip FPS: need more than {} test views, got {}".format(
                warmup, 0 if views is None else len(views)
            ),
            flush=True,
        )
        return None
    t_list = []
    with torch.no_grad():
        for view in tqdm(views, desc="Codec FPS"):
            torch.cuda.synchronize()
            t_start = time.time()
            render(
                view, gaussians, pipe, background,
                use_trained_exp=train_test_exp, separate_sh=separate_sh,
            )
            torch.cuda.synchronize()
            t_list.append(time.time() - t_start)
    fps = 1.0 / (sum(t_list[warmup:]) / float(len(t_list[warmup:])))
    return fps


def evaluate_compressed_scene(dataset, opt, pipe, scene, gaussians, background):
    from compress import encode_model, write_compression_eval
    from metrics import evaluate
    from render import render_set
    from compression.scene_io import restore_side_information
    from compression.scene_codec import MAGIC, decode_scene

    iteration = opt.iterations
    model_path = scene.model_path
    test_cameras = scene.getTestCameras()
    proxy_metrics = {}
    if test_cameras:
        print("\n[CODEC] Rendering final QAT proxy for parity check", flush=True)
        torch.cuda.empty_cache()
        with torch.no_grad():
            settings = SceneCodecConfig().values
            gaussians.enable_compression_proxy(
                QuantizationConfig(
                    xyz_absolute_bits=settings["xyz_bits"],
                    xyz_residual_step=settings["xyz_residual_step"],
                    scale_step=settings["scale_step"],
                    rotation_step=settings["rotation_step"],
                    opacity_step=settings["opacity_step"],
                    feature_step=settings["dc_step"],
                    header_bytes=opt.compression_rate_header_bytes,
                    rate_sample_size=opt.compression_rate_sample_size,
                ),
                estimate_rate=False,
            )
            render_set(
                model_path, "test", iteration, test_cameras, gaussians, pipe,
                background, dataset.train_test_exp, SPARSE_ADAM_AVAILABLE,
            )
        gaussians.clear_compression_proxy()
        evaluate([model_path])
        proxy_metrics = _read_decoded_metrics(model_path, iteration)
        with open(
            os.path.join(model_path, "compression_proxy_metrics.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(proxy_metrics, handle, indent=2, sort_keys=True)

    ply_path = os.path.join(
        model_path, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"
    )
    if not os.path.isfile(ply_path):
        print("\n[ITER {}] Saving Gaussians".format(iteration), flush=True)
        scene.save(iteration)
    if gaussians.appearance_model is not None:
        if not os.path.isfile(os.path.join(model_path, "compression_state.pt")):
            gaussians.save_compression_state(model_path)

    bitstream_path = os.path.join(model_path, "bitstreams", "scene.crgs")
    print("\n[CODEC] Encoding CRGS1 to {}".format(bitstream_path), flush=True)
    encode_result = encode_model(
        model_path, bitstream_path, iteration=iteration,
    )

    decoded_root = os.path.join(model_path, "decoded")
    decoded_ply = os.path.join(
        decoded_root, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"
    )
    print("[CODEC] Decoding to {}".format(decoded_ply), flush=True)
    with open(bitstream_path, "rb") as handle:
        magic = handle.read(len(MAGIC))
    if magic != MAGIC:
        raise ValueError("final codec produced a non-CRGS1 bitstream")
    decode_header = decode_scene(bitstream_path, decoded_ply)
    restore_side_information(decode_header, decoded_root)

    gaussians.clear_compression_proxy()
    gaussians.appearance_model = None
    gaussians.load_ply(decoded_ply, use_train_test_exp=dataset.train_test_exp)

    metrics = {}
    if test_cameras:
        metrics["test_views"] = int(len(test_cameras))
        print("[CODEC] Measuring decoded test FPS (HAC protocol)", flush=True)
        torch.cuda.empty_cache()
        fps = _measure_hac_test_fps(
            test_cameras, gaussians, pipe, background,
            dataset.train_test_exp, SPARSE_ADAM_AVAILABLE,
        )
        if fps is not None:
            metrics["FPS"] = float(fps)
        print("[CODEC] Rendering decoded test views", flush=True)
        torch.cuda.empty_cache()
        with torch.no_grad():
            render_set(
                model_path, "test", iteration, test_cameras, gaussians, pipe,
                background, dataset.train_test_exp, SPARSE_ADAM_AVAILABLE,
            )
        evaluate([model_path])
        metrics.update(_read_decoded_metrics(model_path, iteration))

    summary = write_compression_eval(
        model_path, encode_result, bitstream_path, metrics=metrics
    )
    if proxy_metrics:
        summary["proxy_metrics"] = proxy_metrics
        if "PSNR" in proxy_metrics and "PSNR" in metrics:
            summary["proxy_decoded_psnr_delta"] = abs(
                float(proxy_metrics["PSNR"]) - float(metrics["PSNR"])
            )
        with open(
            os.path.join(model_path, "compression_eval.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
    print(
        "[COMPRESSION EVAL] bitstream_bytes={} MB={:.6f} bpg={:.4f} n_gaussians={} n_pruned={} geometry={} appearance={}".format(
            summary["bitstream_bytes"], summary["bitstream_mb"],
            summary["bits_per_gaussian"], summary["n_gaussians"],
            summary["n_pruned"], summary["geometry_model"],
            summary["appearance_model"],
        ),
        flush=True,
    )
    if metrics:
        fps_msg = ""
        if "FPS" in metrics:
            fps_msg = " FPS={:.2f}".format(float(metrics["FPS"]))
        print(
            "[CODEC EVAL] decoded test PSNR={:.6f} SSIM={:.6f} LPIPS={:.6f}{}".format(
                float(metrics.get("PSNR", float("nan"))),
                float(metrics.get("SSIM", float("nan"))),
                float(metrics.get("LPIPS", float("nan"))),
                fps_msg,
            ),
            flush=True,
        )
    return summary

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
