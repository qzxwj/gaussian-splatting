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
from utils.sps_computation import SPSComputer, SPSConfig
from utils.vcd_densification import compute_vcd_score
from utils.grouping import config_from_args as grouping_config_from_args
from utils.three_axis_densification import (
    ThreeAxisConfig,
    build_three_axis_decision,
    densification_grads,
    has_active_geometry_groups,
)
from utils.structure_groups import compute_visibility_signatures
from utils.four_state_structure import (
    FourStateConfig,
    FourStateTracker,
    build_four_state_decision,
    find_replaceability_candidates,
    verify_redundancy_counterfactual,
    apply_recycle_with_validation,
)
from utils.rr_qat import RRQATConfig
from utils.rr_paper_codec import PaperCodecConfig
from utils.rr_ecvq import RRGS3Config
from utils.rr_schedule import (
    rr_qat_strength,
    rr_rate_weight,
    rr_training_stage,
    validate_rr_schedule,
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
    torch.save((gaussians.capture(), iteration), checkpoint_path)
    metadata = {
        "iteration": int(iteration),
        "next_iteration": int(iteration) + 1,
        "rr_stage": rr_training_stage(iteration, opt) if opt.rr_qat else "disabled",
        "rr_qat_from_iter": int(opt.rr_qat_from_iter),
        "rr_rate_from_iter": int(opt.rr_rate_from_iter),
        "rr_rate_warmup": int(opt.rr_rate_warmup),
        "rr_lambda_rate": float(opt.rr_lambda_rate),
        "rr_v3_rate_weight": float(opt.rr_v3_rate_weight),
        "rr_qat_warmup": int(opt.rr_qat_warmup),
        "rr_mask_from_iter": int(opt.rr_mask_from_iter),
        "rr_codec": opt.rr_codec,
        "rr_entropy_assignment_from_iter": int(opt.rr_entropy_assignment_from_iter),
        "rr_reselect_start_iter": int(opt.rr_reselect_start_iter),
        "rr_reselect_end_iter": int(opt.rr_reselect_end_iter),
        "rr_reselect_interval": int(opt.rr_reselect_interval),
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
    rr_layout_ready = False
    if checkpoint:
        model_params, first_iter = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        rr_layout_ready = len(model_params) >= 17 and gaussians.has_rr_layout()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    grouping_config = grouping_config_from_args(opt)
    densify_sps_computer = None
    three_axis_config = None
    four_state_tracker = None
    rr_qat_config = None
    if opt.four_state_structure and not opt.three_axis_densify:
        raise ValueError("--four_state_structure requires --three_axis_densify")
    if opt.rr_qat and not opt.three_axis_densify:
        raise ValueError("--rr_qat requires --three_axis_densify")
    if opt.rr_qat:
        if opt.rr_codec not in ("rrgs3", "paper", "legacy"):
            raise ValueError("--rr_codec must be rrgs3, paper, or legacy")
        if opt.rr_preset not in ("quality", "balanced", "aggressive"):
            raise ValueError("invalid --rr_preset")
        if opt.rr_codec in ("rrgs3", "paper") and opt.optimizer_type != "default":
            raise ValueError("RRGS2/RRGS3 QAT currently requires --optimizer_type default")
        if opt.rr_codec == "rrgs3":
            if not (
                opt.densify_until_iter < opt.rr_qat_from_iter
                <= opt.rr_rate_from_iter
                <= opt.rr_entropy_assignment_from_iter <= opt.iterations
            ):
                raise ValueError(
                    "RRGS3 schedule must satisfy densify < QAT <= rate "
                    "<= entropy assignment <= iterations"
                )
            validate_rr_schedule(opt)
            if opt.rr_qat_max_initial_psnr_drop < 0:
                raise ValueError("--rr_qat_max_initial_psnr_drop must be non-negative")
            if opt.rr_reselect_interval < 0:
                raise ValueError("--rr_reselect_interval cannot be negative")
            if opt.rr_reselect_interval > 0 and not (
                opt.rr_qat_from_iter < opt.rr_reselect_start_iter
                <= opt.rr_reselect_end_iter < opt.iterations
                and 0.0 <= opt.rr_reselect_margin < 1.0
            ):
                raise ValueError("invalid RRGS3 topology reselection schedule")
        else:
            validate_rr_schedule(opt)
        if opt.rr_lambda_rate < 0:
            raise ValueError("invalid RR rate schedule")
        if opt.rr_codec_group_min_size < 1 or opt.rr_codec_group_max_size < opt.rr_codec_group_min_size:
            raise ValueError("invalid RR codec group bounds")
        if opt.rr_codec != "rrgs3" and (
            opt.rr_vq_codebook_size < 2 or opt.rr_vq_codebook_size > 256
        ):
            raise ValueError("--rr_vq_codebook_size must be in [2, 256]")
        if opt.rr_context_lr <= 0 or opt.rr_vq_loss_weight < 0:
            raise ValueError("invalid RR paper optimizer settings")
        if opt.rr_codec == "paper":
            paper_settings = PaperCodecConfig.for_preset(opt.rr_preset).values
            rr_qat_config = RRQATConfig(
                xyz_absolute_bits=paper_settings["xyz_bits"],
                xyz_residual_step=paper_settings["xyz_residual_step"],
                scale_step=paper_settings["scale_step"],
                rotation_step=paper_settings["rotation_step"],
                opacity_step=paper_settings["opacity_step"],
                feature_step=paper_settings["dc_step"],
                header_bytes=opt.rr_rate_header_bytes,
                rate_sample_size=opt.rr_rate_sample_size,
            )
        elif opt.rr_codec == "legacy":
            rr_qat_config = RRQATConfig.from_args(opt)
        else:
            rr_qat_config = RRGS3Config.from_args(opt)
        rr_qat_config.validate()
        quantization_manifest = rr_qat_config.as_dict()
        quantization_manifest.update({
            "codec": opt.rr_codec,
            "preset": opt.rr_preset,
            "codec_group_min_size": opt.rr_codec_group_min_size,
            "codec_group_max_size": opt.rr_codec_group_max_size,
            "vq_codebook_size": opt.rr_vq_codebook_size,
            "vq_loss_weight": opt.rr_vq_loss_weight,
            "context_learning_rate": opt.rr_context_lr,
            "learned_keep_gate": opt.rr_codec in ("rrgs3", "paper"),
            "densify_until_iter": opt.densify_until_iter,
            "qat_from_iter": opt.rr_qat_from_iter,
            "rate_from_iter": opt.rr_rate_from_iter,
            "rate_warmup": opt.rr_rate_warmup,
            "lambda_rate": opt.rr_lambda_rate,
            "v3_rate_weight": opt.rr_v3_rate_weight,
            "qat_warmup": opt.rr_qat_warmup,
            "mask_from_iter": opt.rr_mask_from_iter,
            "max_initial_psnr_drop": opt.rr_qat_max_initial_psnr_drop,
            "rate_loss_from_iter": opt.rr_rate_from_iter,
            "entropy_assignment_from_iter": opt.rr_entropy_assignment_from_iter,
            "group_mask_lambda": opt.rr_group_mask_lambda,
            "group_mask_learning_rate": opt.rr_group_mask_lr,
            "reselect_start_iter": opt.rr_reselect_start_iter,
            "reselect_end_iter": opt.rr_reselect_end_iter,
            "reselect_interval": opt.rr_reselect_interval,
            "reselect_margin": opt.rr_reselect_margin,
        })
        with open(os.path.join(dataset.model_path, "rr_quantization.json"), "w", encoding="utf-8") as handle:
            json.dump(quantization_manifest, handle, indent=2, sort_keys=True)
    if opt.three_axis_densify:
        if opt.geometry_group_interval <= 0 or opt.three_axis_interval <= 0:
            raise ValueError("three-axis intervals must be positive")
        densify_sps_computer = SPSComputer(SPSConfig.from_args(opt))
        three_axis_config = ThreeAxisConfig.from_args(opt)
        three_axis_config.validate()
        if opt.four_state_structure:
            four_state_tracker = FourStateTracker(FourStateConfig.from_args(opt))
        print(
            f"Three-axis densification: regroup={opt.geometry_group_interval}, "
            f"policy={opt.three_axis_interval}, SPS views={opt.three_axis_sps_views}",
            flush=True,
        )
    if opt.rr_qat and first_iter >= opt.densify_until_iter:
        if not gaussians.has_rr_layout():
            gaussians.build_rr_layout(
                opt.rr_codec_group_min_size, opt.rr_codec_group_max_size
            )
        rr_layout_ready = True
        if opt.rr_codec == "paper" and gaussians.rr_paper_qat is None:
            gaussians.initialize_rr_paper_qat(
                opt.rr_preset, opt.rr_vq_codebook_size,
                opt.rr_rate_sample_size,
            )
        if opt.rr_codec == "paper":
            gaussians.attach_rr_paper_optimizer(opt.rr_context_lr)
        elif opt.rr_codec == "rrgs3":
            if (
                gaussians.rr_v3_qat is not None
                and not (
                    gaussians.rr_v3_qat.uses_group_xyz_normalization
                    or gaussians.rr_v3_qat.uses_level_xyz_normalization
                )
            ):
                if first_iter >= opt.rr_qat_from_iter:
                    raise ValueError(
                        "legacy RRGS3 checkpoint has already entered QAT; "
                        "resume from the structure-finalization checkpoint "
                        "or retrain"
                    )
                print(
                    "[RESUME] Reinitializing legacy RRGS3 codebooks with "
                    "stable level XYZ normalization", flush=True,
                )
                gaussians.discard_rr_v3_qat()
            if gaussians.rr_v3_qat is None:
                v3_info = gaussians.initialize_rr_v3_qat(rr_qat_config)
                print(
                    "[RESUME] RRGS3: roots={} representatives={} members={} quantizers={}".format(
                        v3_info["n_roots"], v3_info["n_representatives"],
                        v3_info["n_members"], v3_info["n_quantizers"],
                    ), flush=True,
                )
            gaussians.attach_rr_v3_optimizer(opt)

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
        "rr_stage", "rate_bpg", "rate_lambda",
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
    topology_event_csv = None
    topology_event_writer = None
    rr_qat_diag_csv = None
    rr_qat_diag_writer = None
    rr_v3_stream_names = tuple(
        prefix + "_" + attr
        for prefix in ("rep", "member")
        for attr in ("xyz", "scale", "rotation", "dc", "sh1", "sh2", "sh3")
    )
    if opt.rr_qat and opt.rr_codec == "rrgs3":
        topology_path = os.path.join(dataset.model_path, "rr_topology_events.csv")
        topology_event_csv = open(
            topology_path, "a" if append_logs else "w", newline=""
        )
        topology_fields = [
            "iteration", "leaf_swaps", "root_swaps", "rdo_improvement",
            "mean_loss_before", "mean_loss_after", "max_loss_increase",
            "accepted", "elapsed_seconds",
        ]
        topology_event_writer = csv.DictWriter(
            topology_event_csv, fieldnames=topology_fields
        )
        if not append_logs or os.path.getsize(topology_path) == 0:
            topology_event_writer.writeheader()
            topology_event_csv.flush()
        rr_qat_diag_path = os.path.join(dataset.model_path, "rr_qat_diagnostics.csv")
        rr_qat_diag_csv = open(
            rr_qat_diag_path, "a" if append_logs else "w", newline=""
        )
        rr_qat_diag_fields = [
            "iteration", "stage", "quantization_strength", "mask_active",
            "photometric_loss", "vq_loss", "vq_weight", "rate_loss",
            "rate_weight", "gs_mask_loss", "sh_mask_loss", "group_mask_loss",
            "xyz_world_rmse", "rate_bpg", "effective_gaussians",
            "sh_active_fraction",
        ] + ["vq_" + name for name in rr_v3_stream_names]
        rr_qat_diag_writer = csv.DictWriter(
            rr_qat_diag_csv, fieldnames=rr_qat_diag_fields
        )
        if not append_logs or os.path.getsize(rr_qat_diag_path) == 0:
            rr_qat_diag_writer.writeheader()
            rr_qat_diag_csv.flush()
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
        "n_under_represented_groups", "n_misallocated_groups",
        "n_reasonable_groups", "n_redundant_groups",
        "n_verified_redundant", "n_recycle", "n_four_state_prune",
        "group_error_threshold",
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

    def rr_proxy_view_losses(
        cameras, rate_constrained, update_index, masks_enabled=True,
    ):
        if not cameras:
            return []
        amount = min(int(opt.rr_reselect_views), len(cameras))
        indices = np.linspace(0, len(cameras) - 1, amount).round().astype(np.int64)
        values = []
        try:
            gaussians.enable_rr_v3_qat(
                update_index=update_index,
                rate_constrained=rate_constrained,
                estimate_rate=False,
                quantization_strength=1.0,
                masks_enabled=masks_enabled,
            )
            with torch.no_grad():
                for camera_index in indices.tolist():
                    camera = cameras[camera_index]
                    rendered = render(
                        camera, gaussians, pipe, background,
                        use_trained_exp=dataset.train_test_exp,
                        separate_sh=SPARSE_ADAM_AVAILABLE,
                    )["render"]
                    if camera.alpha_mask is not None:
                        rendered = rendered * camera.alpha_mask.cuda()
                    target = camera.original_image.cuda()
                    view_l1 = l1_loss(rendered, target)
                    view_ssim = ssim(rendered, target)
                    values.append(float((
                        (1.0 - opt.lambda_dssim) * view_l1
                        + opt.lambda_dssim * (1.0 - view_ssim)
                    ).item()))
        finally:
            gaussians.clear_rr_qat_proxy()
        return values

    def validate_rr_v3_transition(iteration_value):
        cameras = scene.getTrainCameras()
        amount = min(int(opt.rr_reselect_views), len(cameras))
        indices = np.linspace(0, len(cameras) - 1, amount).round().astype(np.int64)

        def render_psnrs():
            values = []
            with torch.no_grad():
                for camera_index in indices.tolist():
                    camera = cameras[camera_index]
                    rendered = render(
                        camera, gaussians, pipe, background,
                        use_trained_exp=dataset.train_test_exp,
                        separate_sh=SPARSE_ADAM_AVAILABLE,
                    )["render"]
                    if camera.alpha_mask is not None:
                        rendered = rendered * camera.alpha_mask.cuda()
                    values.append(float(psnr(
                        rendered, camera.original_image.cuda()
                    ).mean().item()))
            return values

        baseline_psnr = render_psnrs()
        try:
            with torch.no_grad():
                stats = gaussians.enable_rr_v3_qat(
                    update_index=True, rate_constrained=False,
                    estimate_rate=True, quantization_strength=1.0,
                    masks_enabled=False,
                )
                proxy_psnr = render_psnrs()
                vq_loss = float(gaussians.rr_v3_losses["vq_loss"].item())
                xyz_rmse = float(
                    gaussians.rr_v3_losses["xyz_world_rmse"].item()
                )
                rate_bpg_value = float(stats["bits_per_gaussian"].item())
                stream_losses = {
                    name: float(value.item())
                    for name, value in gaussians.rr_v3_losses[
                        "vq_stream_losses"
                    ].items()
                }
        finally:
            gaussians.clear_rr_qat_proxy()
        baseline_mean = float(np.mean(baseline_psnr))
        proxy_mean = float(np.mean(proxy_psnr))
        drop = baseline_mean - proxy_mean
        accepted = bool(
            np.isfinite(proxy_mean) and np.isfinite(vq_loss)
            and np.isfinite(xyz_rmse)
            and drop <= float(opt.rr_qat_max_initial_psnr_drop)
        )
        payload = {
            "iteration": int(iteration_value),
            "views": indices.tolist(),
            "baseline_psnr": baseline_psnr,
            "proxy_psnr": proxy_psnr,
            "baseline_mean_psnr": baseline_mean,
            "proxy_mean_psnr": proxy_mean,
            "psnr_drop": drop,
            "max_allowed_psnr_drop": float(
                opt.rr_qat_max_initial_psnr_drop
            ),
            "vq_loss": vq_loss,
            "xyz_world_rmse": xyz_rmse,
            "rate_bpg": rate_bpg_value,
            "vq_stream_losses": stream_losses,
            "accepted": accepted,
        }
        transition_path = os.path.join(
            dataset.model_path, "rr_qat_transition.json"
        )
        with open(transition_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(
            "[ITER {}] RRGS3 hard-proxy gate: FP32={:.4f}dB QAT={:.4f}dB "
            "drop={:.4f}dB limit={:.4f} accepted={}".format(
                iteration_value, baseline_mean, proxy_mean, drop,
                opt.rr_qat_max_initial_psnr_drop, accepted,
            ), flush=True,
        )
        if not accepted:
            raise FloatingPointError(
                "RRGS3 hard QAT proxy failed transition gate; diagnostic "
                "written to {}".format(transition_path)
            )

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

        if (
            opt.rr_qat and opt.rr_codec == "rrgs3" and rr_layout_ready
            and iteration == opt.rr_qat_from_iter
        ):
            validate_rr_v3_transition(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        topology_due = (
            opt.rr_qat and opt.rr_codec == "rrgs3" and rr_layout_ready
            and opt.rr_reselect_interval > 0
            and opt.rr_reselect_start_iter <= iteration <= opt.rr_reselect_end_iter
            and (iteration - opt.rr_reselect_start_iter) % opt.rr_reselect_interval == 0
        )
        if topology_due:
            topology_t0 = time.perf_counter()
            entropy_assignment = iteration >= opt.rr_entropy_assignment_from_iter
            before_losses = rr_proxy_view_losses(
                scene.getTrainCameras(), entropy_assignment, update_index=True,
                masks_enabled=(iteration >= opt.rr_mask_from_iter),
            )
            topology = gaussians.reselect_rr_v3_topology(
                margin=opt.rr_reselect_margin,
                rate_constrained=entropy_assignment,
            )
            after_losses = rr_proxy_view_losses(
                scene.getTrainCameras(), entropy_assignment, update_index=True,
                masks_enabled=(iteration >= opt.rr_mask_from_iter),
            )
            before_mean = float(np.mean(before_losses)) if before_losses else 0.0
            after_mean = float(np.mean(after_losses)) if after_losses else before_mean
            increases = [
                after - before
                for before, after in zip(before_losses, after_losses)
            ]
            max_increase = max(increases, default=0.0)
            accepted = (
                after_mean - before_mean <= opt.rr_reselect_mean_tolerance
                and max_increase <= opt.rr_reselect_view_tolerance
            )
            if not accepted:
                gaussians.rr_v3_qat.restore_topology(topology["snapshot"])
            elapsed = time.perf_counter() - topology_t0
            event = {
                "iteration": iteration,
                "leaf_swaps": topology["leaf_swaps"],
                "root_swaps": topology["root_swaps"],
                "rdo_improvement": f"{topology['rdo_improvement']:.6f}",
                "mean_loss_before": f"{before_mean:.8f}",
                "mean_loss_after": f"{after_mean:.8f}",
                "max_loss_increase": f"{max_increase:.8f}",
                "accepted": int(accepted),
                "elapsed_seconds": f"{elapsed:.3f}",
            }
            topology_event_writer.writerow(event)
            topology_event_csv.flush()
            print(
                "[ITER {}] RRGS3 topology: leaf_swaps={} root_swaps={} "
                "RDO_gain={:.4f} accepted={} loss_delta={:.6f} elapsed={:.2f}s".format(
                    iteration, topology["leaf_swaps"], topology["root_swaps"],
                    topology["rdo_improvement"], accepted,
                    after_mean - before_mean, elapsed,
                ), flush=True,
            )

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

        rr_stage = rr_training_stage(iteration, opt) if opt.rr_qat else "disabled"
        qat_active = (
            opt.rr_qat and rr_layout_ready and iteration >= opt.rr_qat_from_iter
        )
        rate_active = qat_active and iteration >= opt.rr_rate_from_iter
        qat_strength = rr_qat_strength(iteration, opt) if qat_active else 0.0
        mask_active = (
            qat_active and opt.rr_codec == "rrgs3"
            and iteration >= opt.rr_mask_from_iter
        )
        rate_bpg = torch.zeros((), device=gaussians._xyz.device)
        rate_weight = 0.0
        vq_weight = 0.0
        effective_gaussians = gaussians._xyz.new_tensor(float(gaussians._xyz.shape[0]))
        sh_active_fraction = gaussians._xyz.new_tensor(1.0)
        active_leaf_groups = gaussians._xyz.new_zeros(())
        active_supergroups = gaussians._xyz.new_zeros(())
        group_pruned_gaussians = gaussians._xyz.new_zeros(())
        if qat_active:
            if opt.rr_codec == "rrgs3":
                rate_stats = gaussians.enable_rr_v3_qat(
                    update_index=(iteration - opt.rr_qat_from_iter) % 10 == 0,
                    rate_constrained=(
                        iteration >= opt.rr_entropy_assignment_from_iter
                    ),
                    estimate_rate=True,
                    quantization_strength=qat_strength,
                    masks_enabled=mask_active,
                )
                effective_gaussians = rate_stats["effective_gaussians"]
                sh_active_fraction = rate_stats["sh_active_fraction"]
                active_leaf_groups = rate_stats["active_leaf_groups"]
                active_supergroups = rate_stats["active_supergroups"]
                group_pruned_gaussians = rate_stats["group_pruned_gaussians"]
            elif opt.rr_codec == "paper":
                rate_stats = gaussians.enable_rr_paper_qat(
                    rr_qat_config, estimate_rate=rate_active
                )
            else:
                rate_stats = gaussians.enable_rr_qat(
                    rr_qat_config, estimate_rate=rate_active
                )
            rate_bpg = rate_stats["bits_per_gaussian"]
            rate_weight = rr_rate_weight(iteration, opt) if rate_active else 0.0
            failed = _nonfinite_tensor_names(
                [("qat_proxy." + name, value) for name, value in gaussians._rr_qat_proxy.items()]
                + ([
                    ("rate.bits", rate_stats["bits"]),
                    ("rate.bits_per_gaussian", rate_bpg),
                ] if rate_active else [])
            )
            if failed:
                diagnostic = _write_nonfinite_diagnostic(
                    dataset.model_path, iteration, rr_stage, failed
                )
                gaussians.clear_rr_qat_proxy()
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
            if opt.rr_codec == "rrgs3":
                vq_weight = opt.rr_vq_loss_weight * qat_strength
                loss = loss + vq_weight * gaussians.rr_v3_losses["vq_loss"]
                if rate_active:
                    loss = loss + rate_weight * gaussians.rr_v3_losses["rate_loss"]
                if mask_active:
                    loss = (
                        loss
                        + opt.rr_gs_mask_lambda * gaussians.rr_v3_losses["gs_mask_loss"]
                        + opt.rr_sh_mask_lambda * gaussians.rr_v3_losses["sh_mask_loss"]
                        + opt.rr_group_mask_lambda * gaussians.rr_v3_losses["group_mask_loss"]
                    )
            elif rate_active:
                loss = loss + rate_weight * rate_bpg
            if opt.rr_codec == "paper":
                loss = loss + opt.rr_vq_loss_weight * gaussians.rr_paper_aux_loss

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
            ("rr_paper_aux_loss", gaussians.rr_paper_aux_loss),
        ] + [
            ("rr_v3." + name, value)
            for name, value in gaussians.rr_v3_losses.items()
        ])
        if failed:
            diagnostic = _write_nonfinite_diagnostic(
                dataset.model_path, iteration, rr_stage, failed
            )
            gaussians.clear_rr_qat_proxy()
            raise FloatingPointError(
                "non-finite forward state; diagnostic written to {}".format(diagnostic)
            )
        try:
            loss.backward()
        finally:
            # The proxy graph is valid for one render only; master parameters
            # receive its STE gradients and remain owned by the normal optimizer.
            gaussians.clear_rr_qat_proxy()
        failed = _optimizer_nonfinite_gradients([
            ("gaussians", gaussians.optimizer),
            ("exposure", gaussians.exposure_optimizer),
        ])
        if failed:
            gaussians.optimizer.zero_grad(set_to_none=True)
            gaussians.exposure_optimizer.zero_grad(set_to_none=True)
            diagnostic = _write_nonfinite_diagnostic(
                dataset.model_path, iteration, rr_stage, failed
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
                rr_suffix = ""
                if qat_active and opt.rr_codec == "rrgs3":
                    rr_suffix = " VQ: {:.6f} XYZ-RMSE: {:.6f} Q: {:.3f} masks={}".format(
                        float(gaussians.rr_v3_losses["vq_loss"].detach().item()),
                        float(gaussians.rr_v3_losses["xyz_world_rmse"].detach().item()),
                        qat_strength, int(mask_active),
                    )
                print(
                    "[ITER {}] Loss: {:.7f} Depth Loss: {:.7f} Rate: {:.3f} bpg lambda={:.3g}{}".format(
                        iteration, ema_loss_for_log, ema_Ll1depth_for_log,
                        float(rate_bpg.detach().item()), rate_weight, rr_suffix,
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
                        visibility_signatures = None
                        if opt.four_state_structure:
                            visibility_signatures = compute_visibility_signatures(
                                gaussians, scene.getTrainCameras(), render, pipe, background,
                                n_views=opt.visibility_group_views,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                use_trained_exp=dataset.train_test_exp,
                            )
                        info = gaussians.regroup_geometry(
                            config=grouping_config,
                            visibility_signatures=visibility_signatures,
                        )
                        if four_state_tracker is not None:
                            four_state_tracker.reset()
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
                        if opt.four_state_structure:
                            if sps_scores is None:
                                sps_t0 = time.perf_counter()
                                sps_scores, sps_stats = densify_sps_computer.compute(
                                    gaussians, scene.getTrainCameras(), render, pipe, background,
                                    separate_sh=SPARSE_ADAM_AVAILABLE,
                                    use_trained_exp=dataset.train_test_exp,
                                )
                                sps_seconds += time.perf_counter() - sps_t0
                            four_t0 = time.perf_counter()
                            grouping_inputs = gaussians._grouping_inputs()
                            candidate_mask, _, _ = find_replaceability_candidates(
                                gaussians.geometry_group_id.long(),
                                gaussians.geometry_is_cluster,
                                grouping_inputs[0], grouping_inputs[2], grouping_inputs[3],
                                grouping_inputs[1], sps_scores,
                                four_state_tracker.config,
                            )
                            verified_redundant = verify_redundancy_counterfactual(
                                gaussians, candidate_mask, scene.getTrainCameras(),
                                render, pipe, background,
                                max_candidates=opt.counterfactual_max_candidates,
                                n_views=opt.counterfactual_views,
                                mean_tolerance=opt.counterfactual_mean_tolerance,
                                view_tolerance=opt.counterfactual_view_tolerance,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                use_trained_exp=dataset.train_test_exp,
                            )
                            four_decision = build_four_state_decision(
                                gaussians.geometry_group_id.long(),
                                gaussians.geometry_is_cluster,
                                vcd_score, sps_scores, verified_redundant,
                                four_state_tracker,
                            )
                            gaussians.compression_state_id = four_decision.point_state.clone()
                            policy_mask = four_decision.policy_mask
                            accepted_recycle = apply_recycle_with_validation(
                                gaussians,
                                four_decision.donor_indices,
                                four_decision.recipient_indices,
                                scene.getTrainCameras(), render, pipe, background,
                                n_views=opt.counterfactual_views,
                                mean_tolerance=opt.counterfactual_mean_tolerance,
                                view_tolerance=opt.counterfactual_view_tolerance,
                                separate_sh=SPARSE_ADAM_AVAILABLE,
                                use_trained_exp=dataset.train_test_exp,
                            )
                            policy_stats.update(four_decision.stats)
                            policy_stats["n_recycle"] = accepted_recycle
                            policy_stats["sps_views"] = sps_stats["gradient_views"]
                            policy_seconds += time.perf_counter() - four_t0
                            if bool(four_decision.prune_mask.any()):
                                keep = ~four_decision.prune_mask
                                gaussians.prune_points(four_decision.prune_mask)
                                radii = radii[keep]
                                vcd_score = vcd_score[keep]
                                sps_scores = sps_scores[keep]
                                grads_for_policy = grads_for_policy[keep]
                                policy_mask = policy_mask[keep]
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

            if (
                opt.rr_qat and opt.rr_codec == "rrgs3"
                and gaussians.rr_v3_qat is not None
                and iteration % opt.rr_reactivate_codeword_period == 0
                and iteration < opt.rr_entropy_assignment_from_iter
            ):
                reactivated = gaussians.rr_v3_qat.reactivate_codewords(1e-5)
                print(
                    "[ITER {}] RRGS3 codeword reactivation: {}".format(
                        iteration, sum(reactivated.values())
                    ), flush=True,
                )

            if opt.three_axis_densify and iteration == opt.densify_until_iter:
                group_start = time.perf_counter()
                visibility_signatures = None
                if opt.four_state_structure or opt.rr_qat:
                    visibility_signatures = compute_visibility_signatures(
                        gaussians, scene.getTrainCameras(), render, pipe, background,
                        n_views=opt.visibility_group_views,
                        separate_sh=SPARSE_ADAM_AVAILABLE,
                        use_trained_exp=dataset.train_test_exp,
                    )
                info = gaussians.regroup_geometry(
                    config=grouping_config,
                    visibility_signatures=visibility_signatures,
                )
                if opt.rr_qat:
                    rr_info = gaussians.build_rr_layout(
                        opt.rr_codec_group_min_size,
                        opt.rr_codec_group_max_size,
                    )
                    rr_layout_ready = True
                    if opt.rr_codec == "paper":
                        paper_info = gaussians.initialize_rr_paper_qat(
                            opt.rr_preset, opt.rr_vq_codebook_size,
                            opt.rr_rate_sample_size,
                        )
                        gaussians.attach_rr_paper_optimizer(opt.rr_context_lr)
                        print(
                            "[ITER {}] Paper QAT: roots={} representatives={} SH-rank={} RVQ-stages={}".format(
                                iteration, paper_info["n_roots"],
                                paper_info["n_representatives"], paper_info["sh_rank"],
                                paper_info["rvq_stages"],
                            ),
                            flush=True,
                        )
                    elif opt.rr_codec == "rrgs3":
                        torch.cuda.empty_cache()
                        v3_info = gaussians.initialize_rr_v3_qat(rr_qat_config)
                        gaussians.attach_rr_v3_optimizer(opt)
                        print(
                            "[ITER {}] RRGS3 ECVQ: roots={} representatives={} "
                            "members={} quantizers={}".format(
                                iteration, v3_info["n_roots"],
                                v3_info["n_representatives"], v3_info["n_members"],
                                v3_info["n_quantizers"],
                            ), flush=True,
                        )
                    print(
                        "[ITER {}] Frozen RR layout: groups={} representatives={}".format(
                            iteration, rr_info["n_groups"], rr_info["n_representatives"]
                        ),
                        flush=True,
                    )
                group_elapsed = time.perf_counter() - group_start
                latest_geometry_stats = info
                record_grouping_event(
                    iteration, "three_axis_final_regroup", info, group_elapsed
                )

            # Save and evaluate after structural updates.
            # The last in-loop test would still be the STE proxy; official
            # --rr_qat numbers come from the decoded bitstream after training.
            skip_final_proxy_report = (
                opt.rr_qat
                and iteration == opt.iterations
                and not getattr(opt, "skip_codec", False)
            )
            report_with_qat = (
                qat_active and iteration in testing_iterations and not skip_final_proxy_report
            )
            if report_with_qat:
                if opt.rr_codec == "rrgs3":
                    gaussians.enable_rr_v3_qat(
                        update_index=True,
                        rate_constrained=(iteration >= opt.rr_entropy_assignment_from_iter),
                        estimate_rate=False,
                        quantization_strength=qat_strength,
                        masks_enabled=mask_active,
                    )
                elif opt.rr_codec == "paper":
                    gaussians.enable_rr_paper_qat(
                        rr_qat_config, estimate_rate=False
                    )
                else:
                    gaussians.enable_rr_qat(rr_qat_config, estimate_rate=False)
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
                    gaussians.clear_rr_qat_proxy()
            if iteration in saving_iterations:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                if opt.rr_qat and opt.rr_codec == "paper":
                    gaussians.save_rr_paper_state(scene.model_path)
                elif opt.rr_qat and opt.rr_codec == "rrgs3":
                    gaussians.save_rr_v3_state(scene.model_path)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                _save_checkpoint_with_metadata(
                    gaussians, scene.model_path, iteration, opt
                )
            psnr_val = psnr(image, gt_image).mean().item()
            if qat_active and opt.rr_codec == "rrgs3":
                v3_losses = gaussians.rr_v3_losses
                stream_losses = v3_losses.get("vq_stream_losses", {})
                diagnostic_row = {
                    "iteration": iteration,
                    "stage": rr_stage,
                    "quantization_strength": f"{qat_strength:.8f}",
                    "mask_active": int(mask_active),
                    "photometric_loss": f"{float(photometric_loss.detach().item()):.8f}",
                    "vq_loss": f"{float(v3_losses['vq_loss'].detach().item()):.8f}",
                    "vq_weight": f"{vq_weight:.8g}",
                    "rate_loss": f"{float(v3_losses['rate_loss'].detach().item()):.8f}",
                    "rate_weight": f"{rate_weight:.8g}",
                    "gs_mask_loss": f"{float(v3_losses['gs_mask_loss'].detach().item()):.8f}",
                    "sh_mask_loss": f"{float(v3_losses['sh_mask_loss'].detach().item()):.8f}",
                    "group_mask_loss": f"{float(v3_losses['group_mask_loss'].detach().item()):.8f}",
                    "xyz_world_rmse": f"{float(v3_losses['xyz_world_rmse'].detach().item()):.8f}",
                    "rate_bpg": f"{float(rate_bpg.detach().item()):.6f}",
                    "effective_gaussians": f"{float(effective_gaussians.item()):.3f}",
                    "sh_active_fraction": f"{float(sh_active_fraction.item()):.6f}",
                }
                for name in rr_v3_stream_names:
                    value = stream_losses.get(name)
                    diagnostic_row["vq_" + name] = (
                        f"{float(value.detach().item()):.8f}"
                        if value is not None else ""
                    )
                rr_qat_diag_writer.writerow(diagnostic_row)
                if iteration % 100 == 0:
                    rr_qat_diag_csv.flush()
                if tb_writer:
                    tb_writer.add_scalar(
                        "rr_qat/vq_loss", v3_losses["vq_loss"].item(), iteration
                    )
                    tb_writer.add_scalar(
                        "rr_qat/rate_loss", v3_losses["rate_loss"].item(), iteration
                    )
                    tb_writer.add_scalar(
                        "rr_qat/xyz_world_rmse",
                        v3_losses["xyz_world_rmse"].item(), iteration,
                    )
                    tb_writer.add_scalar(
                        "rr_qat/quantization_strength", qat_strength, iteration
                    )
                    tb_writer.add_scalar(
                        "rr_qat/effective_gaussians",
                        effective_gaussians.item(), iteration,
                    )
                    for name, value in stream_losses.items():
                        tb_writer.add_scalar(
                            "rr_qat/vq_stream/" + name, value.item(), iteration
                        )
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
                "rr_stage": rr_stage,
                "rate_bpg": f"{float(rate_bpg.detach().item()):.6f}" if rate_active else "",
                "rate_lambda": f"{rate_weight:.8g}" if rate_active else "",
            })
            if iteration % 100 == 0:
                log_csv.flush()
    log_csv.close()
    group_event_csv.close()
    if three_axis_csv is not None:
        three_axis_csv.close()
    if topology_event_csv is not None:
        topology_event_csv.close()
    if rr_qat_diag_csv is not None:
        rr_qat_diag_csv.close()
    if opt.rr_qat and not getattr(opt, "skip_codec", False):
        run_rr_codec_eval(dataset, opt, pipe, scene, gaussians, background)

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


def run_rr_codec_eval(dataset, opt, pipe, scene, gaussians, background):
    from compress import encode_model, write_codec_eval
    from metrics import evaluate
    from render import render_set
    from utils.rr_codec import decompress_to_ply, restore_side_information
    from utils.rr_paper_codec import MAGIC_V2, decompress_to_ply_v2
    from utils.rr_v3_codec import MAGIC_V3, decompress_to_ply_v3

    iteration = opt.iterations
    model_path = scene.model_path
    test_cameras = scene.getTestCameras()
    proxy_metrics = {}
    if test_cameras:
        print("\n[CODEC] Rendering final QAT proxy for parity check", flush=True)
        torch.cuda.empty_cache()
        with torch.no_grad():
            if opt.rr_codec == "rrgs3":
                gaussians.enable_rr_v3_qat(
                    update_index=True, rate_constrained=True,
                    estimate_rate=False,
                )
            elif opt.rr_codec == "paper":
                settings = PaperCodecConfig.for_preset(opt.rr_preset).values
                gaussians.enable_rr_paper_qat(
                    RRQATConfig(
                        xyz_absolute_bits=settings["xyz_bits"],
                        xyz_residual_step=settings["xyz_residual_step"],
                        scale_step=settings["scale_step"],
                        rotation_step=settings["rotation_step"],
                        opacity_step=settings["opacity_step"],
                        feature_step=settings["dc_step"],
                        header_bytes=opt.rr_rate_header_bytes,
                        rate_sample_size=opt.rr_rate_sample_size,
                    ),
                    estimate_rate=False,
                )
            else:
                gaussians.enable_rr_qat(
                    RRQATConfig.from_args(opt), estimate_rate=False
                )
            render_set(
                model_path, "test", iteration, test_cameras, gaussians, pipe,
                background, dataset.train_test_exp, SPARSE_ADAM_AVAILABLE,
            )
        gaussians.clear_rr_qat_proxy()
        evaluate([model_path])
        proxy_metrics = _read_decoded_metrics(model_path, iteration)
        with open(
            os.path.join(model_path, "rr_proxy_metrics.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(proxy_metrics, handle, indent=2, sort_keys=True)

    ply_path = os.path.join(
        model_path, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"
    )
    if not os.path.isfile(ply_path):
        print("\n[ITER {}] Saving Gaussians".format(iteration), flush=True)
        scene.save(iteration)
    if opt.rr_codec == "paper" and gaussians.rr_paper_qat is not None:
        if not os.path.isfile(os.path.join(model_path, "rr_paper_state.pt")):
            gaussians.save_rr_paper_state(model_path)
    elif opt.rr_codec == "rrgs3" and gaussians.rr_v3_qat is not None:
        gaussians.save_rr_v3_state(model_path)

    bitstream_path = os.path.join(model_path, "bitstreams", "model.rrgs")
    codec_format = {
        "rrgs3": "rrgs3", "paper": "rrgs2", "legacy": "rrgs1"
    }[opt.rr_codec]
    print("\n[CODEC] Encoding {} to {}".format(codec_format, bitstream_path), flush=True)
    encode_result = encode_model(
        model_path, bitstream_path,
        codec_format=codec_format,
        preset=opt.rr_preset,
        iteration=iteration,
    )

    decoded_root = os.path.join(model_path, "decoded")
    decoded_ply = os.path.join(
        decoded_root, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"
    )
    print("[CODEC] Decoding to {}".format(decoded_ply), flush=True)
    with open(bitstream_path, "rb") as handle:
        magic = handle.read(len(MAGIC_V2))
    if magic == MAGIC_V3:
        decode_header = decompress_to_ply_v3(bitstream_path, decoded_ply)
    elif magic == MAGIC_V2:
        decode_header = decompress_to_ply_v2(bitstream_path, decoded_ply)
    else:
        decode_header = decompress_to_ply(bitstream_path, decoded_ply)
    restore_side_information(decode_header, decoded_root)

    gaussians.clear_rr_qat_proxy()
    gaussians.rr_paper_qat = None
    gaussians.rr_v3_qat = None
    gaussians.load_ply(decoded_ply, use_train_test_exp=dataset.train_test_exp)

    metrics = {}
    if test_cameras:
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

    summary = write_codec_eval(
        model_path, encode_result, bitstream_path, metrics=metrics
    )
    if proxy_metrics:
        summary["proxy_metrics"] = proxy_metrics
        if "PSNR" in proxy_metrics and "PSNR" in metrics:
            summary["proxy_decoded_psnr_delta"] = abs(
                float(proxy_metrics["PSNR"]) - float(metrics["PSNR"])
            )
        with open(
            os.path.join(model_path, "codec_eval.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
    print(
        "[CODEC EVAL] bitstream_bytes={} MB={:.6f} bpg={:.4f} n_gaussians={} n_pruned={} preset={} qat_state_used={}".format(
            summary["bitstream_bytes"], summary["bitstream_mb"],
            summary["bits_per_gaussian"], summary["n_gaussians"],
            summary["n_pruned"], summary.get("preset"), summary["qat_state_used"],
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
