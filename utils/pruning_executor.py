"""Exact, optimizer-safe Gaussian pruning."""

import math

import torch


class PruningExecutor:
    def prepare_pruning(self, sps_scores, target_n):
        if sps_scores.ndim != 1:
            raise ValueError("sps_scores must have shape [N]")
        n_total = int(sps_scores.numel())
        target_n = max(1, min(n_total, int(target_n)))
        n_to_prune = n_total - target_n
        mask = torch.zeros(n_total, dtype=torch.bool, device=sps_scores.device)
        if n_to_prune == 0:
            return mask, math.nan
        if not bool(torch.isfinite(sps_scores).all()):
            raise ValueError("sps_scores contains NaN or Inf")
        prune_indices = torch.topk(
            sps_scores, k=n_to_prune, largest=False, sorted=False
        ).indices
        mask[prune_indices] = True
        threshold = float(sps_scores[prune_indices].max().item())
        return mask, threshold

    def execute(self, gaussians, prune_mask):
        n_before = int(gaussians.get_xyz.shape[0])
        if prune_mask.shape != (n_before,):
            raise ValueError(
                f"prune mask has shape {tuple(prune_mask.shape)}, expected ({n_before},)"
            )
        n_pruned = int(prune_mask.sum().item())
        if n_pruned == 0:
            return 0
        if n_pruned >= n_before:
            raise ValueError("Pruning must retain at least one Gaussian")
        gaussians.prune_points(prune_mask)
        n_after = int(gaussians.get_xyz.shape[0])
        if n_before - n_after != n_pruned:
            raise RuntimeError("Gaussian count does not match the pruning mask")
        if gaussians.is_sketchgs.shape[0] != n_after or gaussians.cluster_id.shape[0] != n_after:
            raise RuntimeError("Grouping labels were not pruned with Gaussian parameters")
        return n_pruned
