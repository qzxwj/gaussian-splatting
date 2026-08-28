"""Full-cloud DBSCAN geometry grouping for three-axis densification."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class GeometryGroupingResult:
    """DBSCAN labels plus a total group assignment for every Gaussian."""

    raw_cluster_id: torch.Tensor
    geometry_group_id: torch.Tensor
    geometry_is_cluster: torch.Tensor
    is_core: torch.Tensor
    stats: Dict[str, Any]


def _default_config() -> Dict[str, Any]:
    return {
        "dbscan": {
            "eps_s_mode": "knn_median",
            "eps_spatial": 0.0,
            "eps_s_knn": 4,
            "eps_s_multiplier": 4.0,
            "eps_direction": 0.2,
            "eps_color": 0.15,
            "eps_log_scale": 0.45,
            "eps_anisotropy": 0.35,
            "min_samples": 8,
        },
        "general": {
            "compute_cluster_stats": True,
            "structure_group_min_size": 8,
            "structure_group_max_size": 256,
            "visibility_jaccard": 0.20,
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
    """Load DBSCAN settings, falling back to built-in defaults."""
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
    with open(config_path, "r", encoding="utf-8") as handle:
        return _merge_dict(config, yaml.safe_load(handle) or {})


def config_from_args(args: Any) -> Dict[str, Any]:
    """Build DBSCAN configuration from command-line arguments."""
    config = load_config(getattr(args, "grouping_config", None))
    dbscan = config["dbscan"]
    for name in (
        "eps_s_mode",
        "eps_spatial",
        "eps_s_knn",
        "eps_s_multiplier",
        "eps_direction",
        "eps_color",
        "eps_log_scale",
        "eps_anisotropy",
        "min_samples",
    ):
        dbscan[name] = getattr(args, name, dbscan[name])
    config["general"]["compute_cluster_stats"] = getattr(
        args, "compute_cluster_stats", config["general"]["compute_cluster_stats"]
    )
    for name in (
        "structure_group_min_size", "structure_group_max_size", "visibility_jaccard"
    ):
        config["general"][name] = getattr(args, name, config["general"][name])
    return config


def build_geometry_groups(
    xyz: torch.Tensor,
    colors: torch.Tensor,
    scalings: torch.Tensor,
    rotations: torch.Tensor,
    config: Optional[Dict[str, Any]] = None,
    visibility_signatures: Optional[torch.Tensor] = None,
) -> GeometryGroupingResult:
    """Run DBSCAN once and map every noise point to its own singleton group."""
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    n_points = int(xyz.shape[0])
    device = xyz.device
    if config is None:
        config = load_config()
    if n_points == 0:
        empty_i = torch.zeros(0, dtype=torch.int32, device=device)
        empty_b = torch.zeros(0, dtype=torch.bool, device=device)
        return GeometryGroupingResult(
            empty_i,
            empty_i.clone(),
            empty_b,
            empty_b.clone(),
            {
                "n_total_points": 0,
                "n_dbscan_clusters": 0,
                "n_geometry_groups": 0,
                "n_noise": 0,
                "n_core": 0,
                "eps_spatial": 0.0,
            },
        )

    from utils.dbscan_clustering import multi_criteria_dbscan, resolve_eps_spatial
    from utils.direction_utils import canonicalize_directions, extract_principal_directions

    dbscan = config["dbscan"]
    rotations = torch.nn.functional.normalize(rotations.float(), p=2, dim=1)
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

    raw_cluster_id, is_core = multi_criteria_dbscan(
        xyz,
        colors,
        directions,
        eps_spatial=eps_spatial,
        eps_direction=float(dbscan["eps_direction"]),
        eps_color=float(dbscan["eps_color"]),
        log_scales=torch.log(scalings.clamp_min(1e-12)),
        eps_log_scale=float(dbscan.get("eps_log_scale", 0.45)),
        eps_anisotropy=float(dbscan.get("eps_anisotropy", 0.35)),
        min_samples=int(dbscan["min_samples"]),
    )
    raw_cluster_id = raw_cluster_id.to(device=device, dtype=torch.int32)
    is_core = is_core.to(device=device, dtype=torch.bool)
    geometry_is_cluster = raw_cluster_id >= 0
    valid_ids = torch.unique(raw_cluster_id[geometry_is_cluster], sorted=True)
    noise_indices = torch.nonzero(~geometry_is_cluster, as_tuple=True)[0]
    from utils.structure_groups import bounded_visibility_partition
    general = config.get("general", {})
    geometry_group_id, geometry_is_cluster, bounded_stats = bounded_visibility_partition(
        raw_cluster_id,
        xyz,
        visibility_signatures=visibility_signatures,
        min_size=int(general.get("structure_group_min_size", 8)),
        max_size=int(general.get("structure_group_max_size", 256)),
        min_jaccard=float(general.get("visibility_jaccard", 0.20)),
    )

    return GeometryGroupingResult(
        raw_cluster_id,
        geometry_group_id,
        geometry_is_cluster,
        is_core,
        {
            "n_total_points": n_points,
            "n_dbscan_clusters": int(valid_ids.numel()),
            "n_geometry_groups": int(torch.unique(geometry_group_id).numel()),
            "n_noise": int(noise_indices.numel()),
            "n_core": int(is_core.sum().item()),
            "eps_spatial": float(eps_spatial),
            "eps_s_mode": str(dbscan.get("eps_s_mode", "knn_median")),
            "eps_direction": float(dbscan["eps_direction"]),
            "eps_color": float(dbscan["eps_color"]),
            "eps_log_scale": float(dbscan.get("eps_log_scale", 0.45)),
            "eps_anisotropy": float(dbscan.get("eps_anisotropy", 0.35)),
            "min_samples": int(dbscan["min_samples"]),
            **bounded_stats,
        },
    )
