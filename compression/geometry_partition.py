"""Deterministic grouping and causal order search for geometry residuals."""

import json
import math

import numpy as np

from compression.entropy import causal_difference, static_int_candidate


MEMBER_ORDERS = ("morton", "greedy_xyz", "greedy_joint_025", "greedy_joint_1", "auto")


def _morton_codes(xyz, bounds=None, bits=10):
    xyz = np.asarray(xyz, dtype=np.float64)
    if not len(xyz):
        return np.empty(0, dtype=np.uint64)
    lo, hi = (xyz.min(0), xyz.max(0)) if bounds is None else bounds
    span = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-12)
    limit = (1 << bits) - 1
    quantized = np.clip(np.rint((xyz - lo) / span * limit), 0, limit).astype(np.uint32)

    def split(values):
        values = values.astype(np.uint64)
        result = np.zeros_like(values)
        for bit in range(bits):
            result |= ((values >> bit) & 1) << (3 * bit)
        return result

    return split(quantized[:, 0]) | (split(quantized[:, 1]) << 1) | (split(quantized[:, 2]) << 2)


def _balanced_chunks(ordered, maximum):
    n = len(ordered)
    if not n:
        return []
    count = int(math.ceil(float(n) / maximum))
    base, remainder = divmod(n, count)
    result, start = [], 0
    for index in range(count):
        size = base + (1 if index < remainder else 0)
        result.append(np.asarray(ordered[start:start + size], dtype=np.int64))
        start += size
    return result


def _build_leaves(xyz, group_id, is_cluster, policy, maximum):
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    bounds = (xyz.min(0), xyz.max(0)) if n else (np.zeros(3), np.ones(3))
    codes = _morton_codes(xyz, bounds)

    def spatial_chunks(indices):
        indices = np.asarray(indices, dtype=np.int64)
        ordered = indices[np.lexsort((indices, codes[indices]))]
        return _balanced_chunks(ordered, maximum)

    if policy == "morton":
        leaves = spatial_chunks(np.arange(n, dtype=np.int64))
    else:
        if group_id is None or is_cluster is None:
            raise ValueError("DBSCAN leaf policies require frozen geometry labels")
        group_id = np.asarray(group_id, dtype=np.int64).reshape(-1)
        is_cluster = np.asarray(is_cluster, dtype=bool).reshape(-1)
        if len(group_id) != n or len(is_cluster) != n:
            raise ValueError("geometry label length mismatch")
        leaves = []
        for value in np.unique(group_id[is_cluster]):
            leaves.extend(spatial_chunks(np.flatnonzero(is_cluster & (group_id == value))))
        noise = np.flatnonzero(~is_cluster)
        if policy == "dbscan_hybrid":
            leaves.extend(spatial_chunks(noise))
        else:
            leaves.extend(np.asarray([index], dtype=np.int64) for index in noise)
    leaves.sort(key=lambda leaf: (int(codes[leaf].min()) if len(leaf) else -1, int(leaf.min()) if len(leaf) else -1))
    if sum(map(len, leaves)) != n or any(len(leaf) > maximum for leaf in leaves):
        raise RuntimeError("invalid causal geometry leaf partition")
    if n:
        covered = np.concatenate(leaves)
        if len(np.unique(covered)) != n or int(covered.min()) != 0 or int(covered.max()) != n - 1:
            raise RuntimeError("causal geometry leaves overlap")
    return leaves


def _representative(leaf, xyz, scale, xyz_floor, scale_floor):
    if len(leaf) == 1:
        return int(leaf[0])
    local_xyz = np.asarray(xyz[leaf], dtype=np.float64)
    local_scale = np.asarray(scale[leaf], dtype=np.float64)
    xyz_center, scale_center = np.median(local_xyz, axis=0), np.median(local_scale, axis=0)
    xyz_mad = np.median(np.abs(local_xyz - xyz_center), axis=0)
    scale_mad = np.median(np.abs(local_scale - scale_center), axis=0)
    score = np.sum(np.abs(local_xyz - xyz_center) / np.maximum(xyz_mad, xyz_floor), axis=1)
    score += np.sum(np.abs(local_scale - scale_center) / np.maximum(scale_mad, scale_floor), axis=1)
    return int(leaf[np.lexsort((leaf, score))[0]])


def base_groups(model, config):
    xyz = np.asarray(model["xyz"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    leaves = _build_leaves(xyz, model.get("group_id"), model.get("is_cluster"), config.leaf_policy, config.leaf_max_size)
    xyz_floor = np.maximum(np.std(xyz, axis=0) * 1e-6, 1e-9) if len(xyz) else np.ones(3)
    scale_floor = np.maximum(np.std(scale, axis=0) * 1e-6, 1e-9) if len(scale) else np.ones(3)
    codes = _morton_codes(xyz)
    result = []
    for leaf in leaves:
        representative = _representative(leaf, xyz, scale, xyz_floor, scale_floor)
        rest = leaf[leaf != representative]
        if len(rest):
            rest = rest[np.lexsort((rest, codes[rest]))]
        result.append(np.concatenate((np.asarray([representative], dtype=np.int64), rest)))
    return result


def _ordered_groups(model, groups, member_order):
    if member_order == "morton":
        return [np.asarray(group, dtype=np.int64).copy() for group in groups]
    weights = {"greedy_xyz": 0.0, "greedy_joint_025": 0.25, "greedy_joint_1": 1.0}
    xyz = np.asarray(model["xyz"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    xyz_std = np.maximum(np.std(xyz, axis=0), 1e-9)
    scale_std = np.maximum(np.std(scale, axis=0), 1e-9)
    alpha = weights[member_order]
    output = []
    for group in groups:
        group = np.asarray(group, dtype=np.int64)
        if len(group) <= 2:
            output.append(group.copy())
            continue
        ordered, remaining = [int(group[0])], group[1:].copy()
        while len(remaining):
            current = ordered[-1]
            xyz_delta = (xyz[remaining] - xyz[current]) / xyz_std
            distance = np.sum(xyz_delta * xyz_delta, axis=1)
            if alpha:
                scale_delta = (scale[remaining] - scale[current]) / scale_std
                distance += alpha * np.sum(scale_delta * scale_delta, axis=1)
            selected = int(np.lexsort((remaining, distance))[0])
            ordered.append(int(remaining[selected]))
            remaining = np.delete(remaining, selected)
        output.append(np.asarray(ordered, dtype=np.int64))
    return output


def _quantize(values, step, origin=0.0):
    result = np.rint((np.asarray(values, dtype=np.float64) - origin) / float(step))
    if result.size and (result.min() < np.iinfo(np.int32).min or result.max() > np.iinfo(np.int32).max):
        raise OverflowError("quantized value exceeds int32")
    return result.astype(np.int32)


def _geometry_transform(model, groups, config):
    lengths = np.asarray([len(group) for group in groups], dtype=np.int32)
    order = np.concatenate(groups) if groups else np.empty(0, dtype=np.int64)
    xyz = np.asarray(model["xyz"][order], dtype=np.float64)
    scale = np.asarray(model["scale"][order], dtype=np.float64)
    bbox_min = np.asarray(model["xyz"], dtype=np.float64).min(0)
    bbox_max = np.asarray(model["xyz"], dtype=np.float64).max(0)
    extent = max(float(np.max(bbox_max - bbox_min)), 1e-12)
    xyz_step = extent * float(config.xyz_step_ratio)
    absolute_xyz = _quantize(xyz, xyz_step, bbox_min)
    absolute_scale = _quantize(scale, config.scale_step)
    starts = np.cumsum(np.concatenate(([0], lengths[:-1].astype(np.int64))))
    rep_xyz_q, rep_scale_q = absolute_xyz[starts], absolute_scale[starts]
    member_xyz, member_scale = [], []
    for group_index, length in enumerate(lengths.tolist()):
        if length <= 1:
            continue
        start, stop = int(starts[group_index]), int(starts[group_index]) + int(length)
        member_xyz.append((absolute_xyz[start + 1:stop].astype(np.int64) - rep_xyz_q[group_index].astype(np.int64)).astype(np.int32))
        member_scale.append((absolute_scale[start + 1:stop].astype(np.int64) - rep_scale_q[group_index].astype(np.int64)).astype(np.int32))
    return {
        "order": order,
        "lengths": lengths,
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "scene_extent": extent,
        "xyz_step": xyz_step,
        "rep_xyz_q": rep_xyz_q,
        "rep_scale_q": rep_scale_q,
        "rep_xyz": rep_xyz_q.astype(np.float64) * xyz_step + bbox_min,
        "rep_scale": rep_scale_q.astype(np.float64) * config.scale_step,
        "member_xyz": np.concatenate(member_xyz) if member_xyz else np.empty((0, 3), dtype=np.int32),
        "member_scale": np.concatenate(member_scale) if member_scale else np.empty((0, 3), dtype=np.int32),
    }


def _candidate_score(kind, blob, metadata):
    description = json.dumps({"kind": kind, **metadata}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return len(blob) + len(description)


def causal_context_plan(model, groups, config):
    requested = MEMBER_ORDERS[:-1] if config.member_order == "auto" else (config.member_order,)
    plans = []
    for priority, member_order in enumerate(requested):
        ordered = _ordered_groups(model, groups, member_order)
        transformed = _geometry_transform(model, ordered, config)
        selected_predictors, selected_candidates = {}, {}
        for family in ("xyz", "scale"):
            values = transformed["member_{}".format(family)]
            for axis in range(3):
                name = "member_{}_{}".format(family, axis)
                raw_blob, raw_meta = static_int_candidate(values[:, axis], config.static_cap_limit)
                raw_meta = {"predictor": "representative", **raw_meta}
                causal_blob, causal_meta = static_int_candidate(causal_difference(values[:, axis], transformed["lengths"]), config.static_cap_limit)
                causal_meta = {"predictor": "previous_member", **causal_meta}
                raw_score = _candidate_score("static_int", raw_blob, raw_meta)
                causal_score = _candidate_score("static_int", causal_blob, causal_meta)
                if causal_score < raw_score:
                    selected_candidates[name] = ("static_int", causal_blob, causal_meta)
                    selected_predictors[name] = "previous_member"
                else:
                    selected_candidates[name] = ("static_int", raw_blob, raw_meta)
                    selected_predictors[name] = "representative"
        selection = {
            "backend": "causal",
            "member_order": member_order,
            "streams": {name: {"predictor": candidate[2]["predictor"], "cap": candidate[2]["cap"]} for name, candidate in selected_candidates.items()},
        }
        score = sum(_candidate_score(*candidate) for candidate in selected_candidates.values())
        score += len(json.dumps(selection, separators=(",", ":"), sort_keys=True).encode("utf-8"))
        plans.append({"member_order": member_order, "priority": priority, "score_bytes": score, "groups": ordered, "transformed": transformed, "selected": selected_candidates, "selected_predictors": selected_predictors})
    winner = min(plans, key=lambda item: (item["score_bytes"], item["priority"]))
    audit = {plan["member_order"]: {"score_bytes": int(plan["score_bytes"]), "selected_predictors": plan["selected_predictors"]} for plan in plans}
    return winner, audit
