"""Four-state local structure policy: reconstruction error x replaceability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


UNDER_REPRESENTED = 0
MISALLOCATED = 1
REASONABLE = 2
REDUNDANT = 3


@dataclass(frozen=True)
class FourStateConfig:
    error_quantile: float = 0.70
    redundancy_ratio: float = 0.30
    ema_decay: float = 0.70
    stability_events: int = 2
    low_sps_quantile: float = 0.30
    spatial_scale: float = 1.0
    log_scale_threshold: float = 0.25
    color_threshold: float = 0.10
    rotation_threshold: float = 0.10
    recycle_per_group: int = 1
    prune_ratio: float = 0.001

    @classmethod
    def from_args(cls, args: Any) -> "FourStateConfig":
        return cls(
            error_quantile=float(args.state_error_quantile),
            redundancy_ratio=float(args.state_redundancy_ratio),
            ema_decay=float(args.state_ema_decay),
            stability_events=int(args.state_stability_events),
            low_sps_quantile=float(args.three_axis_low_sps_quantile),
            spatial_scale=float(args.redundancy_spatial_scale),
            log_scale_threshold=float(args.redundancy_log_scale_threshold),
            color_threshold=float(args.redundancy_color_threshold),
            rotation_threshold=float(args.redundancy_rotation_threshold),
            recycle_per_group=int(args.four_state_recycle_per_group),
            prune_ratio=float(args.four_state_prune_ratio),
        )

    def validate(self) -> None:
        for name, value in (
            ("error_quantile", self.error_quantile),
            ("redundancy_ratio", self.redundancy_ratio),
            ("ema_decay", self.ema_decay),
            ("low_sps_quantile", self.low_sps_quantile),
            ("prune_ratio", self.prune_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.stability_events < 1 or self.recycle_per_group < 0:
            raise ValueError("invalid four-state event count")


@dataclass
class FourStateDecision:
    policy_mask: torch.Tensor
    prune_mask: torch.Tensor
    donor_indices: torch.Tensor
    recipient_indices: torch.Tensor
    point_state: torch.Tensor
    group_error: torch.Tensor
    group_redundancy: torch.Tensor
    stats: Dict[str, Any]


class FourStateTracker:
    """EMA and hysteresis state retained between structural events."""

    def __init__(self, config: FourStateConfig):
        config.validate()
        self.config = config
        self.error_ema = None
        self.redundancy_ema = None
        self.last_state = None
        self.streak = None

    def reset(self):
        """Forget history after a full regroup, whose ids have new semantics."""
        self.error_ema = None
        self.redundancy_ema = None
        self.last_state = None
        self.streak = None

    def update(self, error: torch.Tensor, redundancy: torch.Tensor):
        if self.error_ema is None:
            self.error_ema = error.clone()
            self.redundancy_ema = redundancy.clone()
            self.last_state = torch.full_like(error, REASONABLE, dtype=torch.long)
            self.streak = torch.zeros_like(error, dtype=torch.int16)
        else:
            if self.error_ema.shape != error.shape:
                overlap = min(int(self.error_ema.numel()), int(error.numel()))
                old_error = self.error_ema
                old_redundancy = self.redundancy_ema
                old_state = self.last_state
                old_streak = self.streak
                self.error_ema = error.clone()
                self.redundancy_ema = redundancy.clone()
                self.last_state = torch.full_like(error, REASONABLE, dtype=torch.long)
                self.streak = torch.zeros_like(error, dtype=torch.int16)
                if overlap:
                    self.error_ema[:overlap] = old_error[:overlap]
                    self.redundancy_ema[:overlap] = old_redundancy[:overlap]
                    self.last_state[:overlap] = old_state[:overlap]
                    self.streak[:overlap] = old_streak[:overlap]
            decay = self.config.ema_decay
            self.error_ema.mul_(decay).add_(error * (1.0 - decay))
            self.redundancy_ema.mul_(decay).add_(redundancy * (1.0 - decay))
        positive_error = self.error_ema[self.error_ema > 0]
        error_threshold = (
            torch.quantile(positive_error, self.config.error_quantile)
            if int(positive_error.numel())
            else torch.tensor(float("inf"), device=error.device)
        )
        high_error = (self.error_ema >= error_threshold) & torch.isfinite(error_threshold)
        high_redundancy = self.redundancy_ema >= self.config.redundancy_ratio
        raw_state = torch.full_like(self.last_state, REASONABLE)
        raw_state[high_error & ~high_redundancy] = UNDER_REPRESENTED
        raw_state[high_error & high_redundancy] = MISALLOCATED
        raw_state[~high_error & high_redundancy] = REDUNDANT
        same = raw_state == self.last_state
        self.streak = torch.where(same, self.streak + 1, torch.ones_like(self.streak))
        self.last_state = raw_state.clone()
        stable = self.streak >= self.config.stability_events
        # Unstable groups default to REASONABLE, which performs no irreversible action.
        return (
            torch.where(stable, raw_state, torch.full_like(raw_state, REASONABLE)),
            error_threshold,
        )


def _group_quantile(values: torch.Tensor, group_id: torch.Tensor, n_groups: int, q: float):
    result = torch.zeros(n_groups, dtype=torch.float32, device=values.device)
    for group in torch.unique(group_id, sorted=True).tolist():
        mask = group_id == int(group)
        result[int(group)] = torch.quantile(values[mask].float(), q)
    return result


def find_replaceability_candidates(
    group_id: torch.Tensor,
    is_cluster: torch.Tensor,
    xyz: torch.Tensor,
    scaling: torch.Tensor,
    rotation: torch.Tensor,
    color: torch.Tensor,
    sps: torch.Tensor,
    config: FourStateConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return candidate mask, substitute index, and candidate count per group.

    Candidate generation is deliberately only a cheap prefilter. Rendering-side
    counterfactual verification is required before a candidate becomes redundant.
    """
    n = int(group_id.numel())
    device = group_id.device
    candidate = torch.zeros(n, dtype=torch.bool, device=device)
    substitute = torch.full((n,), -1, dtype=torch.long, device=device)
    if n == 0:
        return candidate, substitute, torch.zeros(0, device=device, dtype=torch.long)
    n_groups = int(group_id.max().item()) + 1
    candidate_counts = torch.zeros(n_groups, dtype=torch.long, device=device)
    low_sps = sps <= torch.quantile(sps.float(), config.low_sps_quantile)
    log_scale = torch.log(scaling.clamp_min(1e-12))
    quat = torch.nn.functional.normalize(rotation.float(), p=2, dim=1)

    # Structure groups are bounded, so exact pairwise comparisons are tractable.
    for group in torch.unique(group_id[is_cluster], sorted=True).tolist():
        members = torch.nonzero((group_id == int(group)) & is_cluster, as_tuple=True)[0]
        if int(members.numel()) < 2:
            continue
        x = xyz[members]
        scale = scaling[members].mean(dim=1).clamp_min(1e-8)
        spatial = torch.cdist(x.float(), x.float()) / (
            0.5 * (scale[:, None] + scale[None, :]) * config.spatial_scale
        )
        scale_distance = torch.cdist(log_scale[members].float(), log_scale[members].float())
        color_distance = torch.cdist(color[members].float(), color[members].float())
        rotation_distance = 1.0 - torch.abs(quat[members] @ quat[members].T)
        compatible = (
            (spatial <= 1.0)
            & (scale_distance <= config.log_scale_threshold)
            & (color_distance <= config.color_threshold)
            & (rotation_distance <= config.rotation_threshold)
        )
        compatible.fill_diagonal_(False)
        distances = spatial + scale_distance + color_distance + rotation_distance
        distances[~compatible] = float("inf")
        nearest_distance, nearest_local = distances.min(dim=1)
        local_candidate = torch.isfinite(nearest_distance) & low_sps[members]
        selected = members[local_candidate]
        if int(selected.numel()) == 0:
            continue
        candidate[selected] = True
        substitute[selected] = members[nearest_local[local_candidate]]
        candidate_counts[int(group)] = int(selected.numel())
    return candidate, substitute, candidate_counts


def build_four_state_decision(
    group_id: torch.Tensor,
    is_cluster: torch.Tensor,
    error_score: torch.Tensor,
    sps_score: torch.Tensor,
    verified_redundant: torch.Tensor,
    tracker: FourStateTracker,
) -> FourStateDecision:
    config = tracker.config
    device = group_id.device
    n = int(group_id.numel())
    if n == 0:
        empty_b = torch.zeros(0, dtype=torch.bool, device=device)
        empty_i = torch.zeros(0, dtype=torch.long, device=device)
        return FourStateDecision(empty_b, empty_b, empty_i, empty_i, empty_i, empty_i.float(), empty_i.float(), {})
    n_groups = int(group_id.max().item()) + 1
    counts = torch.bincount(group_id.long(), minlength=n_groups)
    group_error = _group_quantile(error_score, group_id.long(), n_groups, 0.75)
    redundant_counts = torch.bincount(
        group_id[verified_redundant].long(), minlength=n_groups
    )
    group_redundancy = redundant_counts.float() / counts.clamp_min(1).float()
    stable_state, error_threshold = tracker.update(group_error, group_redundancy)
    point_state = stable_state[group_id.long()]

    # Noise is allowed to follow VCD/gradient densification but never group prune/recycle.
    policy_mask = (point_state == UNDER_REPRESENTED) | (~is_cluster & (error_score > 0))
    prune_mask = verified_redundant & (point_state == REDUNDANT) & is_cluster
    max_prune = int(np.floor(n * config.prune_ratio))
    prune_indices = torch.nonzero(prune_mask, as_tuple=True)[0]
    if max_prune <= 0:
        prune_mask.zero_()
    elif int(prune_indices.numel()) > max_prune:
        order = torch.argsort(sps_score[prune_indices], stable=True)
        keep = prune_indices[order[:max_prune]]
        prune_mask.zero_()
        prune_mask[keep] = True

    donors: List[int] = []
    recipients: List[int] = []
    for group in torch.nonzero(stable_state == MISALLOCATED, as_tuple=True)[0].tolist():
        donor_pool = torch.nonzero(
            verified_redundant & (group_id == int(group)), as_tuple=True
        )[0]
        recipient_pool = torch.nonzero(
            (group_id == int(group)) & ~verified_redundant, as_tuple=True
        )[0]
        if int(donor_pool.numel()) == 0 or int(recipient_pool.numel()) == 0:
            continue
        donor_order = torch.argsort(sps_score[donor_pool], stable=True)
        recipient_order = torch.argsort(error_score[recipient_pool], descending=True, stable=True)
        amount = min(config.recycle_per_group, int(donor_pool.numel()), int(recipient_pool.numel()))
        donors.extend(donor_pool[donor_order[:amount]].tolist())
        recipients.extend(recipient_pool[recipient_order[:amount]].tolist())

    donor_tensor = torch.tensor(donors, dtype=torch.long, device=device)
    recipient_tensor = torch.tensor(recipients, dtype=torch.long, device=device)
    stats = {
        "n_under_represented_groups": int(((stable_state == UNDER_REPRESENTED) & (counts > 0)).sum().item()),
        "n_misallocated_groups": int(((stable_state == MISALLOCATED) & (counts > 0)).sum().item()),
        "n_reasonable_groups": int(((stable_state == REASONABLE) & (counts > 0)).sum().item()),
        "n_redundant_groups": int(((stable_state == REDUNDANT) & (counts > 0)).sum().item()),
        "n_verified_redundant": int(verified_redundant.sum().item()),
        "n_recycle": int(donor_tensor.numel()),
        "n_four_state_prune": int(prune_mask.sum().item()),
        "group_error_threshold": float(error_threshold.item()),
    }
    return FourStateDecision(
        policy_mask, prune_mask, donor_tensor, recipient_tensor, point_state,
        group_error, group_redundancy, stats,
    )


def verify_redundancy_counterfactual(
    gaussians,
    candidate_mask: torch.Tensor,
    cameras,
    render_func,
    pipe,
    background,
    max_candidates: int = 256,
    n_views: int = 4,
    mean_tolerance: float = 0.001,
    view_tolerance: float = 0.005,
    separate_sh: bool = False,
    use_trained_exp: bool = False,
) -> torch.Tensor:
    """Validate removable candidates by recursive batched ablation."""
    verified = torch.zeros_like(candidate_mask, dtype=torch.bool)
    candidates = torch.nonzero(candidate_mask, as_tuple=True)[0]
    if int(candidates.numel()) == 0:
        return verified
    # Lower opacity first; cap makes the expensive check predictable.
    order = torch.argsort(gaussians.get_opacity[candidates, 0], stable=True)
    candidates = candidates[order[:max_candidates]]
    count = min(max(1, int(n_views)), len(cameras))
    selected = [cameras[i] for i in torch.linspace(0, len(cameras) - 1, count).round().long().tolist()]

    def losses():
        values = []
        with torch.no_grad():
            for camera in selected:
                image = render_func(
                    camera, gaussians, pipe, background,
                    separate_sh=separate_sh, use_trained_exp=use_trained_exp,
                )["render"]
                gt = camera.original_image.to(device=image.device, dtype=image.dtype)
                values.append(float(torch.abs(image - gt).mean().item()))
        return np.asarray(values, dtype=np.float64)

    baseline = losses()
    disabled_raw = gaussians.inverse_opacity_activation(
        torch.full((1,), 1e-6, device=gaussians._opacity.device)
    ).item()

    def validate_batch(batch: torch.Tensor):
        if int(batch.numel()) == 0:
            return
        original = gaussians._opacity.data[batch].clone()
        try:
            gaussians._opacity.data[batch] = disabled_raw
            ablated = losses()
        finally:
            gaussians._opacity.data[batch] = original
        relative = (ablated - baseline) / np.maximum(baseline, 1e-12)
        if float(relative.mean()) <= mean_tolerance and float(relative.max()) <= view_tolerance:
            verified[batch] = True
        elif int(batch.numel()) > 1:
            midpoint = int(batch.numel()) // 2
            validate_batch(batch[:midpoint])
            validate_batch(batch[midpoint:])

    validate_batch(candidates)
    return verified


def apply_recycle_with_validation(
    gaussians,
    donor_indices: torch.Tensor,
    recipient_indices: torch.Tensor,
    cameras,
    render_func,
    pipe,
    background,
    n_views: int = 4,
    mean_tolerance: float = 0.001,
    view_tolerance: float = 0.005,
    separate_sh: bool = False,
    use_trained_exp: bool = False,
) -> int:
    """Apply budget-neutral recycle and roll it back if rendering regresses."""
    if int(donor_indices.numel()) == 0:
        return 0
    count = min(max(1, int(n_views)), len(cameras))
    selected = [cameras[i] for i in torch.linspace(0, len(cameras) - 1, count).round().long().tolist()]

    def losses():
        values = []
        with torch.no_grad():
            for camera in selected:
                image = render_func(
                    camera, gaussians, pipe, background,
                    separate_sh=separate_sh, use_trained_exp=use_trained_exp,
                )["render"]
                gt = camera.original_image.to(device=image.device, dtype=image.dtype)
                values.append(float(torch.abs(image - gt).mean().item()))
        return np.asarray(values, dtype=np.float64)

    baseline = losses()
    snapshot = gaussians.snapshot_points(donor_indices)
    gaussians.recycle_points(donor_indices, recipient_indices)
    changed = losses()
    relative = (changed - baseline) / np.maximum(baseline, 1e-12)
    if float(relative.mean()) > mean_tolerance or float(relative.max()) > view_tolerance:
        gaussians.restore_points(snapshot)
        return 0
    return int(donor_indices.numel())
