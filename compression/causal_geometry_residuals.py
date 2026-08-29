"""Causal Representative--Residual coding for Gaussian geometry.

The reconstruction lattice is deliberately independent of the entropy
predictor: representatives and members are all quantized on one global xyz /
log-scale lattice.  Representative and previous-member residuals are merely
two lossless integer transforms from which the encoder selects the smaller
static-rANS stream.  Consequently the differentiable proxy and decoder have
the same geometry even when the selected causal predictor changes.
"""

from dataclasses import dataclass

import numpy as np
import torch

from compression.geometry_partition import base_groups, causal_context_plan
from compression.quantization import sampled_entropy_bits


@dataclass(frozen=True)
class GeometryResidualConfig:
    # The former five-point scan's quality point (point 0).
    xyz_step_ratio: float = 2.0 ** -22
    scale_step: float = 2.0 ** -14
    leaf_max_size: int = 16
    leaf_policy: str = "dbscan_hybrid"
    member_order: str = "auto"
    static_cap_limit: int = 4095

    def validate(self):
        if self.leaf_policy not in ("morton", "dbscan_strict", "dbscan_hybrid"):
            raise ValueError("invalid causal geometry leaf policy")
        if self.member_order not in ("morton", "greedy_xyz", "greedy_joint_025", "greedy_joint_1", "auto"):
            raise ValueError("invalid causal geometry member order")
        if self.leaf_max_size < 2 or self.leaf_max_size > 255:
            raise ValueError("causal geometry leaf_max_size must be in [2, 255]")
        if self.xyz_step_ratio <= 0 or self.scale_step <= 0:
            raise ValueError("causal geometry quantization steps must be positive")
        if self.static_cap_limit < 3:
            raise ValueError("causal geometry static cap must be at least 3")


def _numpy(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def build_geometry_state(model, config=None):
    """Freeze V3 groups/order/bounds at the topology-finalization iteration."""
    config = config or GeometryResidualConfig()
    config.validate()
    n = len(model["xyz"])
    if n < 1:
        raise ValueError("cannot build causal geometry for an empty model")
    groups = base_groups(model, config)
    plan, order_audit = causal_context_plan(model, groups, config)
    transformed = plan["transformed"]
    order = np.asarray(transformed["order"], dtype=np.int64)
    lengths = np.asarray(transformed["lengths"], dtype=np.int32)
    if int(lengths.sum()) != n or len(np.unique(order)) != n:
        raise RuntimeError("invalid causal geometry partition")
    return {
        "format": "causal_geometry_residuals",
        "version": 1,
        "order": order,
        "lengths": lengths,
        "bbox_min": np.asarray(transformed["bbox_min"], dtype=np.float64),
        "bbox_max": np.asarray(transformed["bbox_max"], dtype=np.float64),
        "xyz_step": float(transformed["xyz_step"]),
        "xyz_step_ratio": float(config.xyz_step_ratio),
        "scale_step": float(config.scale_step),
        "leaf_max_size": int(config.leaf_max_size),
        "leaf_policy": config.leaf_policy,
        "member_order": plan["member_order"],
        "static_cap_limit": int(config.static_cap_limit),
        "order_audit": order_audit,
    }


def normalize_geometry_state(state, n=None, validate_permutation=True):
    result = dict(state)
    if result.get("format") != "causal_geometry_residuals":
        raise ValueError("not an causal geometry causal geometry state")
    result["order"] = _numpy(result["order"], np.int64).reshape(-1)
    result["lengths"] = _numpy(result["lengths"], np.int32).reshape(-1)
    result["bbox_min"] = _numpy(result["bbox_min"], np.float64).reshape(3)
    result["bbox_max"] = _numpy(result["bbox_max"], np.float64).reshape(3)
    if n is None:
        n = len(result["order"])
    if (
        len(result["order"]) != n or int(result["lengths"].sum()) != n
        or (validate_permutation and len(np.unique(result["order"])) != n)
        or (n and (int(result["order"].min()) != 0 or int(result["order"].max()) != n - 1))
    ):
        raise ValueError("causal geometry state does not cover the model")
    if float(result["xyz_step"]) <= 0 or float(result["scale_step"]) <= 0:
        raise ValueError("invalid causal geometry quantization step")
    return result


def geometry_hierarchy(state, n=None):
    """Return the single-level Representative+Residual graph in V3 order."""
    state = normalize_geometry_state(state, n)
    order, lengths = state["order"], state["lengths"]
    count = len(order)
    parents = np.full(count, -1, dtype=np.int64)
    kinds = np.full(count, 2, dtype=np.uint8)
    group_id = np.empty(count, dtype=np.int64)
    is_representative = np.zeros(count, dtype=bool)
    cursor = 0
    for group, length in enumerate(lengths.tolist()):
        stop = cursor + int(length)
        kinds[cursor] = 0
        is_representative[cursor] = True
        group_id[cursor:stop] = group
        parents[cursor + 1:stop] = cursor
        cursor = stop
    return {
        "order": order.copy(), "parents": parents, "kinds": kinds,
        "group_id": group_id, "is_representative": is_representative,
        "leaf_lengths": lengths.astype(np.uint16),
        "super_lengths": np.ones(len(lengths), dtype=np.uint8),
    }


def geometry_parent_tables(state, n=None):
    hierarchy = geometry_hierarchy(state, n)
    order = hierarchy["order"]
    parents = np.full(len(order), -1, dtype=np.int64)
    child = hierarchy["parents"] >= 0
    parents[order[child]] = order[hierarchy["parents"][child]]
    kinds = np.empty(len(order), dtype=np.int64)
    kinds[order] = hierarchy["kinds"].astype(np.int64)
    return parents, kinds


def quantize_geometry(xyz, log_scale, state):
    state = normalize_geometry_state(state, len(xyz))
    xyz_q = np.rint(
        (np.asarray(xyz, dtype=np.float64) - state["bbox_min"])
        / float(state["xyz_step"])
    )
    scale_q = np.rint(
        np.asarray(log_scale, dtype=np.float64) / float(state["scale_step"])
    )
    for name, values in (("xyz", xyz_q), ("scale", scale_q)):
        if values.size and (
            values.min() < np.iinfo(np.int32).min
            or values.max() > np.iinfo(np.int32).max
        ):
            raise OverflowError("{} causal lattice exceeds int32".format(name))
    return xyz_q.astype(np.int32), scale_q.astype(np.int32)


def _ste_lattice(values, origin, step, strength):
    quantized = torch.round((values - origin) / step) * step + origin
    hard = values + (quantized - values).detach()
    return values + float(strength) * (hard - values)


def build_geometry_proxy(
    xyz, log_scale, state, strength=1.0, estimate_rate=True,
    rate_sample_size=65536,
):
    """Differentiable global-lattice proxy plus a causal entropy estimate."""
    # The state was fully validated when the QAT module was constructed.  Do
    # not sort a 0.8M-entry permutation again on every training iteration.
    state = normalize_geometry_state(
        state, int(xyz.shape[0]), validate_permutation=False
    )
    device, dtype = xyz.device, xyz.dtype
    origin = torch.as_tensor(state["bbox_min"], device=device, dtype=dtype)
    xyz_step = float(state["xyz_step"])
    scale_step = float(state["scale_step"])
    xyz_q = _ste_lattice(xyz, origin, xyz_step, strength)
    scale_q = _ste_lattice(
        log_scale, log_scale.new_zeros((1, 3)), scale_step, strength
    )
    zero = xyz.new_zeros(())
    streams = {
        "geometry_representative_xyz": zero, "geometry_member_xyz": zero,
        "geometry_representative_scale": zero, "geometry_member_scale": zero,
    }
    if estimate_rate:
        order = torch.as_tensor(state["order"], device=device, dtype=torch.long)
        canonical_xyz = xyz[order]
        canonical_scale = log_scale[order]
        lengths = state["lengths"].astype(np.int64)
        starts = np.cumsum(np.concatenate(([0], lengths[:-1])))
        rep_indices = torch.as_tensor(starts, device=device, dtype=torch.long)
        member_indices = []
        previous_indices = []
        representative_indices = []
        for start, length in zip(starts.tolist(), lengths.tolist()):
            for offset in range(1, int(length)):
                member_indices.append(start + offset)
                previous_indices.append(start + offset - 1)
                representative_indices.append(start)
        streams["geometry_representative_xyz"] = sampled_entropy_bits(
            canonical_xyz[rep_indices] - origin, xyz_step, rate_sample_size
        )
        streams["geometry_representative_scale"] = sampled_entropy_bits(
            canonical_scale[rep_indices], scale_step, rate_sample_size
        )
        if member_indices:
            members = torch.as_tensor(member_indices, device=device, dtype=torch.long)
            previous = torch.as_tensor(previous_indices, device=device, dtype=torch.long)
            representatives = torch.as_tensor(
                representative_indices, device=device, dtype=torch.long
            )
            for family, values, step in (
                ("xyz", canonical_xyz, xyz_step),
                ("scale", canonical_scale, scale_step),
            ):
                rep_delta = values[members] - values[representatives]
                causal_delta = values[members] - values[previous]
                rep_bits = sampled_entropy_bits(
                    rep_delta, step, rate_sample_size, center=0.0
                )
                causal_bits = sampled_entropy_bits(
                    causal_delta, step, rate_sample_size, center=0.0
                )
                # The bitstream makes the same per-axis selection.  A detached
                # selector keeps the chosen branch differentiable.
                streams["geometry_member_" + family] = torch.where(
                    causal_bits.detach() < rep_bits.detach(), causal_bits, rep_bits
                )
    total = sum(streams.values())
    return {
        "xyz": xyz_q, "scaling": torch.exp(scale_q),
    }, {
        "bits": total,
        "bits_per_gaussian": total / float(max(int(xyz.shape[0]), 1)),
        "geometry_bits": total, "streams": streams,
    }
