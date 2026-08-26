"""Adaptive splitting and IQR outlier handling for SketchGS/PatchGS grouping."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None


def compute_split_k(mse_combined: float, tau_max: float, min_k: int = 2, max_k: int = 4) -> int:
    if tau_max <= 0:
        raise ValueError("tau_max must be positive")
    k = int(math.ceil(float(mse_combined) / float(tau_max))) + 1
    return max(int(min_k), min(int(max_k), k))


def _kmeans_labels(features: torch.Tensor, k: int, max_iter: int = 50) -> torch.Tensor:
    """Small deterministic K-means fallback when sklearn is unavailable."""
    n = int(features.shape[0])
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=features.device)
    k = max(1, min(int(k), n))
    if KMeans is not None:
        labels = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300).fit_predict(
            features.detach().cpu().numpy()
        )
        return torch.from_numpy(labels).to(device=features.device, dtype=torch.long)

    order = torch.argsort(features[:, 0])
    centroids = features[order[torch.linspace(0, n - 1, k, device=features.device).long()]].clone()
    labels = torch.zeros(n, dtype=torch.long, device=features.device)
    for _ in range(max_iter):
        dist = torch.cdist(features.float(), centroids.float())
        new_labels = dist.argmin(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for idx in range(k):
            mask = labels == idx
            if bool(mask.any()):
                centroids[idx] = features[mask].mean(dim=0)
    return labels


def split_high_error_cluster(
    cluster_xyz: torch.Tensor,
    cluster_scaling: torch.Tensor,
    cluster_rotation: torch.Tensor,
    cluster_opacity: torch.Tensor,
    cluster_colors: torch.Tensor,
    mse_combined: float,
    tau_max: float,
    beta_residual: float = 0.5,
    min_k: int = 2,
    max_k: int = 4,
) -> torch.Tensor:
    n = int(cluster_xyz.shape[0])
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=cluster_xyz.device)
    k = compute_split_k(mse_combined, tau_max, min_k=min_k, max_k=max_k)
    k = min(k, n)

    xyz_min = cluster_xyz.min(dim=0).values
    xyz_range = (cluster_xyz.max(dim=0).values - xyz_min).clamp_min(1e-8)
    xyz_norm = (cluster_xyz - xyz_min) / xyz_range

    rotation = cluster_rotation.float()
    attrs = [
        cluster_scaling.float(),
        rotation if rotation.shape[1] <= 4 else rotation[:, :4],
        cluster_opacity.float().reshape(n, -1),
        cluster_colors.float(),
    ]
    residual = torch.cat(
        [(attr - attr.mean(dim=0, keepdim=True)).abs() for attr in attrs],
        dim=1,
    )
    r_min = residual.min(dim=0).values
    r_range = (residual.max(dim=0).values - r_min).clamp_min(1e-8)
    residual = (residual - r_min) / r_range

    features = torch.cat(
        [float(beta_residual) * residual, (1.0 - float(beta_residual)) * xyz_norm.float()],
        dim=1,
    )
    return _kmeans_labels(features, k)


def process_cluster_recursive(
    xyz: torch.Tensor,
    scaling: torch.Tensor,
    rotation: torch.Tensor,
    opacity: torch.Tensor,
    colors: torch.Tensor,
    tau_max: float,
    max_degree: int = 10,
    max_recursion_depth: int = 5,
    current_depth: int = 0,
    beta_residual: float = 0.5,
    min_k: int = 2,
    max_k: int = 4,
    s_min: int = 100,
    initial_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    n = int(xyz.shape[0])
    if n == 0:
        return {
            "is_sketchgs": torch.zeros(0, dtype=torch.bool, device=xyz.device),
            "cluster_id": torch.zeros(0, dtype=torch.int32, device=xyz.device),
            "mse_at_acceptance": float("inf"),
            "n_final_clusters": 0,
            "rejection_history": [],
        }

    from utils.polynomial_fit import cluster_meets_mse_threshold, evaluate_cluster_quality

    quality = initial_quality
    if quality is None:
        try:
            quality = evaluate_cluster_quality(
                xyz, scaling, rotation, opacity, colors, max_degree=max_degree
            )
        except Exception as exc:
            return {
                "is_sketchgs": torch.zeros(n, dtype=torch.bool, device=xyz.device),
                "cluster_id": torch.full((n,), -1, dtype=torch.int32, device=xyz.device),
                "mse_at_acceptance": float("inf"),
                "n_final_clusters": 0,
                "rejection_history": [{"depth": current_depth, "error": str(exc)}],
            }

    best_mse = float(quality["best_mse"])
    history = [
        {
            "depth": current_depth,
            "mse": best_mse,
            "degree": int(quality["best_degree"]),
            "accepted": cluster_meets_mse_threshold(quality, tau_max),
        }
    ]
    if cluster_meets_mse_threshold(quality, tau_max):
        if n < int(s_min):
            return {
                "is_sketchgs": torch.zeros(n, dtype=torch.bool, device=xyz.device),
                "cluster_id": torch.full((n,), -1, dtype=torch.int32, device=xyz.device),
                "mse_at_acceptance": best_mse,
                "n_final_clusters": 0,
                "rejection_history": history + [{"reason": "below_s_min"}],
            }
        return {
            "is_sketchgs": torch.ones(n, dtype=torch.bool, device=xyz.device),
            "cluster_id": torch.zeros(n, dtype=torch.int32, device=xyz.device),
            "mse_at_acceptance": best_mse,
            "n_final_clusters": 1,
            "rejection_history": history,
        }
    if best_mse < tau_max:
        return {
            "is_sketchgs": torch.zeros(n, dtype=torch.bool, device=xyz.device),
            "cluster_id": torch.full((n,), -1, dtype=torch.int32, device=xyz.device),
            "mse_at_acceptance": best_mse,
            "n_final_clusters": 0,
            "rejection_history": history + [{"reason": "unstructured_attribute"}],
        }
    if current_depth >= max_recursion_depth or n < max(int(min_k), int(s_min)):
        return {
            "is_sketchgs": torch.zeros(n, dtype=torch.bool, device=xyz.device),
            "cluster_id": torch.full((n,), -1, dtype=torch.int32, device=xyz.device),
            "mse_at_acceptance": best_mse,
            "n_final_clusters": 0,
            "rejection_history": history + [{"reason": "max_depth_or_too_small"}],
        }

    labels = split_high_error_cluster(
        xyz,
        scaling,
        rotation,
        opacity,
        colors,
        mse_combined=best_mse,
        tau_max=tau_max,
        beta_residual=beta_residual,
        min_k=min_k,
        max_k=max_k,
    )
    if torch.unique(labels).numel() < 2:
        return {
            "is_sketchgs": torch.zeros(n, dtype=torch.bool, device=xyz.device),
            "cluster_id": torch.full((n,), -1, dtype=torch.int32, device=xyz.device),
            "mse_at_acceptance": best_mse,
            "n_final_clusters": 0,
            "rejection_history": history + [{"reason": "split_failed"}],
        }

    is_sketchgs = torch.zeros(n, dtype=torch.bool, device=xyz.device)
    cluster_id = torch.full((n,), -1, dtype=torch.int32, device=xyz.device)
    next_cluster = 0
    accepted_mses = []
    full_history = history
    for label in torch.unique(labels).tolist():
        local_mask = labels == int(label)
        local_indices = torch.nonzero(local_mask, as_tuple=True)[0]
        result = process_cluster_recursive(
            xyz[local_indices],
            scaling[local_indices],
            rotation[local_indices],
            opacity[local_indices],
            colors[local_indices],
            tau_max=tau_max,
            max_degree=max_degree,
            max_recursion_depth=max_recursion_depth,
            current_depth=current_depth + 1,
            beta_residual=beta_residual,
            min_k=min_k,
            max_k=max_k,
            s_min=s_min,
        )
        local_sketch = result["is_sketchgs"].to(device=xyz.device)
        local_cluster = result["cluster_id"].to(device=xyz.device)
        for cid in torch.unique(local_cluster[local_sketch & (local_cluster >= 0)]).tolist():
            pick = local_sketch & (local_cluster == int(cid))
            global_indices = local_indices[pick]
            is_sketchgs[global_indices] = True
            cluster_id[global_indices] = next_cluster
            next_cluster += 1
        if result["n_final_clusters"] > 0:
            accepted_mses.append(float(result["mse_at_acceptance"]))
        full_history.extend(result.get("rejection_history", []))

    return {
        "is_sketchgs": is_sketchgs,
        "cluster_id": cluster_id,
        "mse_at_acceptance": float(np.mean(accepted_mses)) if accepted_mses else best_mse,
        "n_final_clusters": next_cluster,
        "rejection_history": full_history,
    }


def detect_scaling_outliers_iqr(
    cluster_data: torch.Tensor,
    multiplier: float = 1.5
) -> torch.BoolTensor:
    N = cluster_data.shape[0]
    if N == 0:
        return torch.zeros((0,), dtype=torch.bool, device=cluster_data.device)

    cluster_data = cluster_data.float()
    q1 = torch.quantile(cluster_data, 0.25, dim=0)
    q3 = torch.quantile(cluster_data, 0.75, dim=0)
    iqr = q3 - q1
    lower_fence = q1 - multiplier * iqr
    upper_fence = q3 + multiplier * iqr
    return (cluster_data < lower_fence).any(dim=1) | (cluster_data > upper_fence).any(dim=1)
