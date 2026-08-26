"""Group-budget policy for VCD + full-cloud DBSCAN + SPS densification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass(frozen=True)
class ThreeAxisConfig:
    min_samples: int = 8
    low_sps_quantile: float = 0.30
    low_sps_fraction: float = 0.70
    budget_ratio: float = 0.25
    budget_min: int = 1
    budget_max: int = 4

    @classmethod
    def from_args(cls, args: Any) -> "ThreeAxisConfig":
        return cls(
            min_samples=int(getattr(args, "min_samples", 8)),
            low_sps_quantile=float(getattr(args, "three_axis_low_sps_quantile", 0.30)),
            low_sps_fraction=float(getattr(args, "three_axis_low_sps_fraction", 0.70)),
            budget_ratio=float(getattr(args, "three_axis_budget_ratio", 0.25)),
            budget_min=int(getattr(args, "three_axis_budget_min", 1)),
            budget_max=int(getattr(args, "three_axis_budget_max", 4)),
        )

    def validate(self) -> None:
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2")
        if not 0.0 <= self.low_sps_quantile <= 1.0:
            raise ValueError("three_axis_low_sps_quantile must be in [0, 1]")
        if not 0.0 <= self.low_sps_fraction <= 1.0:
            raise ValueError("three_axis_low_sps_fraction must be in [0, 1]")
        if not 0.0 < self.budget_ratio <= 1.0:
            raise ValueError("three_axis_budget_ratio must be in (0, 1]")
        if self.budget_min < 1 or self.budget_max < self.budget_min:
            raise ValueError("invalid three-axis budget bounds")


@dataclass
class ThreeAxisDecision:
    policy_mask: torch.Tensor
    stats: Dict[str, Any]


def densification_grads(gaussians) -> torch.Tensor:
    """Return the same finite gradient statistic used by densify_and_prune."""
    grads = gaussians.xyz_gradient_accum / gaussians.denom
    return torch.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)


def _validate_vectors(*vectors: torch.Tensor) -> int:
    if not vectors:
        return 0
    n = int(vectors[0].reshape(-1).shape[0])
    if any(int(vector.reshape(-1).shape[0]) != n for vector in vectors[1:]):
        raise ValueError("three-axis vector lengths do not match")
    return n


def active_mask(grads, vcd_scores, grad_threshold, vcd_threshold):
    grad_values = torch.linalg.vector_norm(grads.reshape(grads.shape[0], -1), dim=1)
    return (grad_values >= float(grad_threshold)) & (
        vcd_scores.reshape(-1) > float(vcd_threshold)
    )


def has_active_geometry_groups(
    geometry_group_id,
    geometry_is_cluster,
    grads,
    vcd_scores,
    grad_threshold,
    vcd_threshold,
    min_samples,
) -> bool:
    """Cheap precheck used to avoid SPS when no real DBSCAN group can be gated."""
    n = _validate_vectors(
        geometry_group_id, geometry_is_cluster, vcd_scores,
        grads.reshape(grads.shape[0], -1)[:, 0],
    )
    if n == 0:
        return False
    group_id = geometry_group_id.reshape(-1).long()
    if bool((group_id < 0).any()):
        raise ValueError("geometry_group_id must cover every Gaussian")
    real = geometry_is_cluster.reshape(-1).bool()
    active = active_mask(grads, vcd_scores, grad_threshold, vcd_threshold)
    possible = active & real
    if not bool(possible.any()):
        return False
    counts = torch.bincount(group_id, minlength=int(group_id.max().item()) + 1)
    return bool((counts[group_id[possible]] >= int(min_samples)).any())


def _percentile_rank(values: torch.Tensor) -> torch.Tensor:
    count = int(values.numel())
    if count <= 1:
        return torch.ones_like(values, dtype=torch.float32)
    unique, inverse = torch.unique(values.float(), sorted=True, return_inverse=True)
    if int(unique.numel()) == 1:
        return torch.ones_like(values, dtype=torch.float32)
    unique_ranks = torch.linspace(0.0, 1.0, unique.numel(), device=values.device)
    return unique_ranks[inverse]


def build_three_axis_decision(
    geometry_group_id,
    geometry_is_cluster,
    grads,
    vcd_scores,
    sps_scores,
    grad_threshold,
    vcd_threshold,
    config: ThreeAxisConfig,
) -> ThreeAxisDecision:
    """Limit growth in dense groups whose active members are mostly low-SPS."""
    config.validate()
    n = _validate_vectors(
        geometry_group_id,
        geometry_is_cluster,
        vcd_scores,
        sps_scores,
        grads.reshape(grads.shape[0], -1)[:, 0],
    )
    device = geometry_group_id.device
    policy_mask = torch.ones(n, dtype=torch.bool, device=device)
    if n == 0:
        return ThreeAxisDecision(policy_mask, {
            "n_active": 0, "n_low_sps_groups": 0, "n_budget_suppressed": 0,
        })

    group_id = geometry_group_id.reshape(-1).to(device=device, dtype=torch.long)
    real = geometry_is_cluster.reshape(-1).to(device=device, dtype=torch.bool)
    vcd = vcd_scores.reshape(-1).to(device=device, dtype=torch.float32)
    sps = sps_scores.reshape(-1).to(device=device, dtype=torch.float32)
    grads = grads.to(device=device)
    if bool((group_id < 0).any()):
        raise ValueError("geometry_group_id must cover every Gaussian")
    if not bool(torch.isfinite(sps).all()):
        raise ValueError("SPS contains non-finite values")

    active = active_mask(grads, vcd, grad_threshold, vcd_threshold)
    if not bool(active.any()):
        return ThreeAxisDecision(policy_mask, {
            "n_active": 0, "n_low_sps_groups": 0, "n_budget_suppressed": 0,
        })

    grad_values = torch.linalg.vector_norm(grads.reshape(n, -1), dim=1)
    low_threshold = torch.quantile(sps[active], config.low_sps_quantile)
    n_groups = int(group_id.max().item()) + 1
    counts = torch.bincount(group_id, minlength=n_groups)
    active_real = active & real
    active_counts = torch.bincount(group_id[active_real], minlength=n_groups)
    low_counts = torch.bincount(
        group_id[active_real & (sps <= low_threshold)], minlength=n_groups
    )
    candidate_flags = (active_counts > 0) & (counts >= config.min_samples)
    low_group_flags = candidate_flags & (
        low_counts.float() / active_counts.clamp_min(1).float()
        >= config.low_sps_fraction
    )
    candidate_groups = torch.nonzero(candidate_flags, as_tuple=True)[0]
    low_group_ids = torch.nonzero(low_group_flags, as_tuple=True)[0]
    low_active_indices = torch.nonzero(
        active & low_group_flags[group_id], as_tuple=True
    )[0]
    if int(low_active_indices.numel()) > 0:
        group_order = torch.argsort(group_id[low_active_indices], stable=True)
        low_active_indices = low_active_indices[group_order]
        _, low_group_sizes = torch.unique_consecutive(
            group_id[low_active_indices], return_counts=True
        )
    else:
        low_group_sizes = torch.zeros(0, dtype=torch.long, device=device)

    low_groups = int(low_group_ids.numel())
    eligible_before = 0
    eligible_after = 0

    offset = 0
    for group_size in low_group_sizes.tolist():
        n_active = int(group_size)
        group_active = low_active_indices[offset:offset + n_active]
        offset += n_active
        eligible_before += n_active
        budget = max(
            config.budget_min,
            min(config.budget_max, int(math.ceil(n_active * config.budget_ratio))),
        )
        budget = min(budget, n_active)
        priority = (
            0.50 * _percentile_rank(sps[group_active])
            + 0.25 * _percentile_rank(vcd[group_active])
            + 0.25 * _percentile_rank(grad_values[group_active])
        )
        # group_active is globally sorted; stable sorting makes global index the tie-breaker.
        keep_local = torch.argsort(priority, descending=True, stable=True)[:budget]
        policy_mask[group_active] = False
        policy_mask[group_active[keep_local]] = True
        eligible_after += budget

    return ThreeAxisDecision(policy_mask, {
        "n_active": int(active.sum().item()),
        "n_candidate_groups": int(candidate_groups.numel()),
        "n_low_sps_groups": low_groups,
        "n_budget_eligible_before": eligible_before,
        "n_budget_eligible_after": eligible_after,
        "n_budget_suppressed": eligible_before - eligible_after,
        "sps_low_threshold": float(low_threshold.item()),
    })
