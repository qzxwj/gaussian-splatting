"""DBSCAN + polynomial grouping utilities for SketchGS/PatchGS labels."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import torch


GROUP_SCHEDULES = {"interval", "rps_event", "final"}


def grouping_event_reason(
    schedule: str,
    iteration: int,
    total_iterations: int,
    interval: int,
    did_prune: bool,
) -> Optional[str]:
    """Return why grouping should run at this iteration, or None."""
    if schedule not in GROUP_SCHEDULES:
        choices = ", ".join(sorted(GROUP_SCHEDULES))
        raise ValueError(f"Unknown group schedule {schedule!r}; expected one of: {choices}")
    if interval <= 0:
        raise ValueError("group_interval must be positive")

    reasons = []
    if schedule == "interval" and iteration % interval == 0:
        reasons.append("interval")
    elif schedule == "rps_event" and did_prune:
        reasons.append("rps_prune")

    if schedule in {"rps_event", "final"} and iteration == total_iterations:
        reasons.append("final")
    return "+".join(reasons) if reasons else None


def _default_config() -> Dict[str, Any]:
    return {
        "dbscan": {
            "eps_s_mode": "knn_median",
            "eps_spatial": 0.0,
            "eps_s_knn": 4,
            "eps_s_multiplier": 4.0,
            "eps_direction": 0.2,
            "eps_color": 0.15,
            "min_samples": 8,
        },
        "polynomial_fitting": {
            "max_degree": 10,
            "mse_threshold": 0.03,
            "s_min": 100,
            "weight_scaling": 0.25,
            "weight_rotation": 0.25,
            "weight_opacity": 0.25,
            "weight_color": 0.25,
        },
        "adaptive_splitting": {
            "iqr_multiplier": 1.5,
            "max_recursion_depth": 5,
            "beta_residual": 0.5,
            "min_k": 2,
            "max_k": 4,
        },
        "general": {
            "reorganization_interval": 1000,
            "compute_cluster_stats": True,
        },
    }


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_dict(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load grouping config when PyYAML is available; otherwise return defaults."""
    config = _default_config()
    if config_path is None:
        candidates = [
            os.path.join(os.path.dirname(__file__), "..", "configs", "grouping_config.yaml"),
            os.path.join(os.getcwd(), "configs", "grouping_config.yaml"),
        ]
        config_path = next((path for path in candidates if os.path.exists(path)), None)
    if not config_path or not os.path.exists(config_path):
        return config
    try:
        import yaml
    except ImportError:
        print("Warning: PyYAML is not installed; using built-in grouping defaults")
        return config
    with open(config_path, "r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    return _merge_dict(config, user_config)


def config_from_args(args: Any) -> Dict[str, Any]:
    """Build DBSCAN + polynomial config from argparse/ParamGroup values."""
    config = load_config(getattr(args, "grouping_config", None))
    config["dbscan"].update(
        {
            "eps_s_mode": getattr(args, "eps_s_mode", config["dbscan"]["eps_s_mode"]),
            "eps_spatial": getattr(args, "eps_spatial", config["dbscan"]["eps_spatial"]),
            "eps_s_knn": getattr(args, "eps_s_knn", config["dbscan"]["eps_s_knn"]),
            "eps_s_multiplier": getattr(
                args, "eps_s_multiplier", config["dbscan"]["eps_s_multiplier"]
            ),
            "eps_direction": getattr(args, "eps_direction", config["dbscan"]["eps_direction"]),
            "eps_color": getattr(args, "eps_color", config["dbscan"]["eps_color"]),
            "min_samples": getattr(args, "min_samples", config["dbscan"]["min_samples"]),
        }
    )
    config["polynomial_fitting"].update(
        {
            "max_degree": getattr(args, "max_degree", config["polynomial_fitting"]["max_degree"]),
            "mse_threshold": getattr(
                args, "mse_threshold", config["polynomial_fitting"]["mse_threshold"]
            ),
            "s_min": getattr(args, "s_min", config["polynomial_fitting"]["s_min"]),
        }
    )
    config["adaptive_splitting"].update(
        {
            "iqr_multiplier": getattr(
                args, "iqr_multiplier", config["adaptive_splitting"]["iqr_multiplier"]
            ),
            "max_recursion_depth": getattr(
                args,
                "max_recursion_depth",
                config["adaptive_splitting"]["max_recursion_depth"],
            ),
            "beta_residual": getattr(
                args, "beta_residual", config["adaptive_splitting"]["beta_residual"]
            ),
        }
    )
    config["general"]["compute_cluster_stats"] = getattr(
        args, "compute_cluster_stats", config["general"]["compute_cluster_stats"]
    )
    return config


def build_sketch_patch_groups(
    xyz: torch.Tensor,
    colors: torch.Tensor,
    scalings: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.BoolTensor, torch.IntTensor, Dict[str, Any]]:
    """Partition Gaussians into SketchGS members and PatchGS/noise members."""
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    if config is None:
        config = load_config()
    from utils.direction_utils import canonicalize_directions, extract_principal_directions
    from utils.dbscan_clustering import multi_criteria_dbscan, resolve_eps_spatial
    from utils.polynomial_fit import (
        canonicalize_quaternions,
        cluster_meets_mse_threshold,
        evaluate_cluster_quality,
    )
    from utils.cluster_processing import detect_scaling_outliers_iqr, process_cluster_recursive

    device = xyz.device
    n_points = int(xyz.shape[0])
    if n_points == 0:
        return (
            torch.zeros(0, dtype=torch.bool, device=device),
            torch.zeros(0, dtype=torch.int32, device=device),
            {"n_total_points": 0, "n_sketchgs": 0, "n_patchgs": 0, "n_clusters": 0},
        )

    dbscan = config["dbscan"]
    poly = config["polynomial_fitting"]
    split = config["adaptive_splitting"]
    s_min = int(poly.get("s_min", 100))
    rotations = canonicalize_quaternions(rotations)
    directions = canonicalize_directions(
        extract_principal_directions(scalings, rotations, activated=True)
    )
    if str(dbscan.get("eps_s_mode", "knn_median")) == "fixed":
        eps_spatial = float(dbscan["eps_spatial"])
    else:
        eps_spatial = resolve_eps_spatial(
            xyz,
            knn=int(dbscan.get("eps_s_knn", 4)),
            multiplier=float(dbscan.get("eps_s_multiplier", 4.0)),
            fallback=float(dbscan.get("eps_spatial", 0.0)),
        )
    initial_cluster_id, is_core = multi_criteria_dbscan(
        xyz,
        colors,
        directions,
        eps_spatial=eps_spatial,
        eps_direction=float(dbscan["eps_direction"]),
        eps_color=float(dbscan["eps_color"]),
        min_samples=int(dbscan["min_samples"]),
    )

    is_sketchgs = torch.zeros(n_points, dtype=torch.bool, device=device)
    cluster_id = torch.full((n_points,), -1, dtype=torch.int32, device=device)
    cluster_details = []
    next_cluster_id = 0

    for raw_id in torch.unique(initial_cluster_id[initial_cluster_id >= 0]).tolist():
        mask = initial_cluster_id == int(raw_id)
        member_indices = torch.nonzero(mask, as_tuple=True)[0]
        if int(member_indices.numel()) < max(2, s_min):
            continue

        c_xyz = xyz[member_indices]
        c_colors = colors[member_indices]
        c_scalings = scalings[member_indices]
        c_rotations = rotations[member_indices]
        c_opacities = opacities[member_indices]
        quality = evaluate_cluster_quality(
            c_xyz,
            c_scalings,
            c_rotations,
            c_opacities,
            c_colors,
            max_degree=int(poly["max_degree"]),
            weight_scaling=float(poly["weight_scaling"]),
            weight_rotation=float(poly["weight_rotation"]),
            weight_opacity=float(poly["weight_opacity"]),
            weight_color=float(poly["weight_color"]),
        )
        best_mse = float(quality["best_mse"])
        accepted_mask = None
        local_cluster_id = None
        tau_max = float(poly["mse_threshold"])
        if cluster_meets_mse_threshold(quality, tau_max):
            accepted_mask = torch.ones(member_indices.numel(), dtype=torch.bool, device=device)
            outliers = detect_scaling_outliers_iqr(
                c_scalings, multiplier=float(split["iqr_multiplier"])
            )
            accepted_mask = accepted_mask & ~outliers
            if int(accepted_mask.sum().item()) < s_min:
                accepted_mask = torch.zeros_like(accepted_mask)
            local_cluster_id = torch.zeros(member_indices.numel(), dtype=torch.int32, device=device)
        elif best_mse < tau_max:
            # Combined MSE is already under tau_max; a single unstructured
            # channel is hiding in the average. Splitting would only make
            # subclusters more constant and inflate SketchGS.
            accepted_mask = torch.zeros(member_indices.numel(), dtype=torch.bool, device=device)
            local_cluster_id = torch.full(
                (member_indices.numel(),), -1, dtype=torch.int32, device=device
            )
        else:
            result = process_cluster_recursive(
                c_xyz,
                c_scalings,
                c_rotations,
                c_opacities,
                c_colors,
                tau_max=tau_max,
                max_degree=int(poly["max_degree"]),
                max_recursion_depth=int(split["max_recursion_depth"]),
                beta_residual=float(split["beta_residual"]),
                min_k=int(split["min_k"]),
                max_k=int(split["max_k"]),
                s_min=s_min,
                initial_quality=quality,
            )
            accepted_mask = result["is_sketchgs"].to(device=device)
            local_cluster_id = result["cluster_id"].to(device=device)

        if bool(accepted_mask.any()):
            local_valid = torch.unique(local_cluster_id[accepted_mask & (local_cluster_id >= 0)])
            remap = {
                int(old.item()): next_cluster_id + i for i, old in enumerate(local_valid)
            }
            for old, new in remap.items():
                local_mask = accepted_mask & (local_cluster_id == old)
                global_idx = member_indices[local_mask]
                is_sketchgs[global_idx] = True
                cluster_id[global_idx] = int(new)
            cluster_details.append(
                {
                    "source_cluster_id": int(raw_id),
                    "n_members": int(member_indices.numel()),
                    "n_sketchgs": int(accepted_mask.sum().item()),
                    "best_mse": best_mse,
                    "best_degree": int(quality["best_degree"]),
                    "n_output_clusters": len(remap),
                }
            )
            next_cluster_id += len(remap)
        else:
            cluster_details.append(
                {
                    "source_cluster_id": int(raw_id),
                    "n_members": int(member_indices.numel()),
                    "n_sketchgs": 0,
                    "best_mse": best_mse,
                    "best_degree": int(quality["best_degree"]),
                    "n_output_clusters": 0,
                }
            )

    n_sketch = int(is_sketchgs.sum().item())
    return (
        is_sketchgs,
        cluster_id,
        {
            "n_total_points": n_points,
            "n_sketchgs": n_sketch,
            "n_patchgs": n_points - n_sketch,
            "n_clusters": next_cluster_id,
            "n_initial_clusters": int(torch.unique(initial_cluster_id[initial_cluster_id >= 0]).numel()),
            "n_noise": int((initial_cluster_id < 0).sum().item()),
            "n_core": int(is_core.sum().item()),
            "cluster_details": cluster_details,
            "parameters": {
                "eps_spatial": float(eps_spatial),
                "eps_s_mode": str(dbscan.get("eps_s_mode", "knn_median")),
                "eps_direction": float(dbscan["eps_direction"]),
                "eps_color": float(dbscan["eps_color"]),
                "mse_threshold": float(poly["mse_threshold"]),
                "s_min": s_min,
            },
        },
    )


def labels_are_consistent(is_sketchgs: torch.Tensor, cluster_id: torch.Tensor, n_points=None) -> bool:
    """Validate SketchGS/PatchGS label semantics.

    Cluster IDs need not stay compact between regrouping passes because ordinary
    opacity/size pruning can remove every member of a cluster and leave gaps.
    """
    if n_points is not None and int(is_sketchgs.shape[0]) != int(n_points):
        return False
    if int(is_sketchgs.shape[0]) != int(cluster_id.shape[0]):
        return False
    if is_sketchgs.numel() == 0:
        return True
    sketch = is_sketchgs.reshape(-1).bool()
    cid = cluster_id.reshape(-1).long()
    if bool((cid[~sketch] != -1).any()):
        return False
    if bool((cid[sketch] < 0).any()):
        return False
    return True


def group_size_stats(cluster_id: torch.Tensor):
    """Return n_clusters, min, mean, max over SketchGS clusters."""
    valid = cluster_id.reshape(-1).long()
    valid = valid[valid >= 0]
    if valid.numel() == 0:
        return 0, 0, 0.0, 0
    counts = torch.bincount(valid)
    counts = counts[counts > 0]
    return (
        int(counts.numel()),
        int(counts.min().item()),
        float(counts.float().mean().item()),
        int(counts.max().item()),
    )
