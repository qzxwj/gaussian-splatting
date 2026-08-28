"""Deterministic bounded and visibility-aware Gaussian structure groups."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def _morton_codes(xyz: np.ndarray, bits: int = 10) -> np.ndarray:
    if xyz.shape[0] == 0:
        return np.empty(0, dtype=np.uint64)
    lo = xyz.min(axis=0)
    span = np.maximum(xyz.max(axis=0) - lo, 1e-12)
    q = np.clip(np.rint((xyz - lo) / span * ((1 << bits) - 1)), 0, (1 << bits) - 1).astype(np.uint32)

    def split(value):
        value = value.astype(np.uint64)
        out = np.zeros_like(value)
        for bit in range(bits):
            out |= ((value >> bit) & 1) << (3 * bit)
        return out

    return split(q[:, 0]) | (split(q[:, 1]) << 1) | (split(q[:, 2]) << 2)


def _jaccard_bits(left: int, right: int) -> float:
    union = bin(int(left | right)).count("1")
    if union == 0:
        return 1.0
    return bin(int(left & right)).count("1") / float(union)


def bounded_visibility_partition(
    raw_cluster_id: torch.Tensor,
    xyz: torch.Tensor,
    visibility_signatures: Optional[torch.Tensor] = None,
    min_size: int = 8,
    max_size: int = 256,
    min_jaccard: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Split DBSCAN components into local groups and keep noise as singletons.

    The operation is deterministic: raw cluster id, Morton code, visibility
    signature, and original index form the complete ordering/tie break.
    """
    if min_size < 1 or max_size < min_size:
        raise ValueError("invalid structure group size bounds")
    device = raw_cluster_id.device
    labels = raw_cluster_id.detach().cpu().numpy().astype(np.int64, copy=False)
    xyz_np = xyz.detach().cpu().numpy().astype(np.float64, copy=False)
    if visibility_signatures is None:
        signatures = np.zeros(labels.shape[0], dtype=np.uint64)
        use_visibility = False
    else:
        signatures = visibility_signatures.detach().cpu().numpy().astype(np.uint64, copy=False)
        if signatures.shape != labels.shape:
            raise ValueError("visibility signature length does not match Gaussian count")
        use_visibility = True

    assignment = np.full(labels.shape[0], -1, dtype=np.int64)
    is_cluster = labels >= 0
    next_group = 0
    sizes = []
    for raw_id in np.unique(labels[is_cluster]):
        members = np.flatnonzero(labels == raw_id)
        codes = _morton_codes(xyz_np[members])
        order = np.lexsort((members, signatures[members], codes))
        ordered = members[order]
        chunks = []
        current = []
        reference_signature = 0
        for index in ordered.tolist():
            compatible = (
                not use_visibility
                or not current
                or _jaccard_bits(int(signatures[index]), reference_signature) >= min_jaccard
            )
            if current and (len(current) >= max_size or not compatible):
                chunks.append(current)
                current = []
            if not current:
                reference_signature = int(signatures[index])
            else:
                reference_signature |= int(signatures[index])
            current.append(index)
        if current:
            chunks.append(current)

        # Avoid tiny tail chunks when the preceding chunk has room.
        merged = []
        for chunk in chunks:
            if merged and len(chunk) < min_size and len(merged[-1]) + len(chunk) <= max_size:
                merged[-1].extend(chunk)
            else:
                merged.append(chunk)
        for chunk in merged:
            assignment[np.asarray(chunk, dtype=np.int64)] = next_group
            sizes.append(len(chunk))
            next_group += 1

    noise = np.flatnonzero(~is_cluster)
    assignment[noise] = np.arange(next_group, next_group + noise.size, dtype=np.int64)
    next_group += noise.size
    if bool((assignment < 0).any()):
        raise RuntimeError("bounded partition did not assign every Gaussian")
    stats = {
        "n_structure_groups": int(next_group),
        "n_bounded_cluster_groups": int(len(sizes)),
        "largest_structure_group": int(max(sizes, default=1)),
        "mean_structure_group": float(np.mean(sizes)) if sizes else 1.0,
        "visibility_refined": bool(use_visibility),
    }
    return (
        torch.from_numpy(assignment.astype(np.int32)).to(device),
        torch.from_numpy(is_cluster).to(device),
        stats,
    )


def compute_visibility_signatures(
    gaussians,
    cameras,
    render_func,
    pipe,
    background,
    n_views: int = 8,
    separate_sh: bool = False,
    use_trained_exp: bool = False,
) -> torch.Tensor:
    """Encode visibility in up to 63 deterministic camera samples as int64 bits."""
    if n_views <= 0 or n_views > 63:
        raise ValueError("visibility_group_views must be in [1, 63]")
    if not cameras:
        raise ValueError("visibility-aware grouping requires cameras")
    count = min(int(n_views), len(cameras))
    camera_indices = torch.linspace(0, len(cameras) - 1, count).round().long().tolist()
    signatures = torch.zeros(
        gaussians.get_xyz.shape[0], dtype=torch.int64, device=gaussians.get_xyz.device
    )
    with torch.no_grad():
        for bit, camera_index in enumerate(camera_indices):
            package = render_func(
                cameras[camera_index], gaussians, pipe, background,
                separate_sh=separate_sh, use_trained_exp=use_trained_exp,
            )
            visible = package["radii"].reshape(-1) > 0
            signatures[visible] |= 1 << bit
    return signatures
