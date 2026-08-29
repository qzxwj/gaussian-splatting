"""Explicit 3D Gaussian PLY, hierarchy, and side-information utilities."""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
from plyfile import PlyData, PlyElement



def _morton_codes(xyz: np.ndarray, bits: int = 10) -> np.ndarray:
    if len(xyz) == 0:
        return np.empty(0, dtype=np.uint64)
    lo = xyz.min(0)
    span = np.maximum(xyz.max(0) - lo, 1e-12)
    q = np.clip(np.rint((xyz - lo) / span * ((1 << bits) - 1)), 0, (1 << bits) - 1).astype(np.uint32)

    def split(values):
        values = values.astype(np.uint64)
        result = np.zeros_like(values)
        for bit in range(bits):
            result |= ((values >> bit) & 1) << (3 * bit)
        return result

    return split(q[:, 0]) | (split(q[:, 1]) << 1) | (split(q[:, 2]) << 2)


def _quat_normalize(quaternion: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    result = quaternion / np.maximum(norm, 1e-12)
    flip = result[..., :1] < 0
    return np.where(flip, -result, result)


def _quat_conjugate(q):
    result = q.copy()
    result[..., 1:] *= -1
    return result


def _quat_multiply(left, right):
    w1, x1, y1, z1 = np.moveaxis(left, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(right, -1, 0)
    return np.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), axis=-1)


def _quat_to_matrix(q):
    q = _quat_normalize(np.asarray(q, dtype=np.float64))
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), axis=-1).reshape(q.shape[:-1] + (3, 3))


def _quat_log(q):
    q = _quat_normalize(q)
    vector = q[..., 1:]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, np.clip(q[..., :1], 1e-12, None))
    return vector / np.maximum(norm, 1e-12) * angle


def _quat_exp(rotation_vector):
    angle = np.linalg.norm(rotation_vector, axis=-1, keepdims=True)
    half = 0.5 * angle
    axis = rotation_vector / np.maximum(angle, 1e-12)
    return _quat_normalize(np.concatenate((np.cos(half), axis * np.sin(half)), axis=-1))




def robust_representative(indices, xyz, scale, rotation, dc):
    if len(indices) == 1:
        return int(indices[0])
    local_xyz = xyz[indices]
    local_scale = scale[indices]
    local_dc = dc[indices]
    center_xyz = np.median(local_xyz, axis=0)
    center_scale = np.median(local_scale, axis=0)
    center_dc = np.median(local_dc, axis=0)
    xyz_norm = np.linalg.norm(local_xyz - center_xyz, axis=1) / max(np.median(np.exp(local_scale)), 1e-8)
    scale_norm = np.linalg.norm(local_scale - center_scale, axis=1)
    dc_norm = np.linalg.norm(local_dc - center_dc, axis=1)
    q = _quat_normalize(rotation[indices])
    reference_q = q[0]
    rotation_distance = 1.0 - np.abs(q @ reference_q)
    score = xyz_norm + scale_norm + dc_norm + rotation_distance
    return int(indices[np.lexsort((indices, score))[0]])


def build_codec_groups(
    xyz: np.ndarray,
    group_id: np.ndarray = None,
    is_cluster: np.ndarray = None,
    min_size: int = 8,
    max_size: int = 32,
) -> List[np.ndarray]:
    """Create deterministic bounded groups; DBSCAN noise stays singleton."""
    n = len(xyz)
    if min_size < 1 or max_size < min_size:
        raise ValueError("invalid codec group bounds")
    if group_id is None or is_cluster is None:
        codes = _morton_codes(xyz)
        ordered = np.lexsort((np.arange(n), codes))
        return [ordered[start:start + max_size] for start in range(0, n, max_size)]
    group_id = np.asarray(group_id, dtype=np.int64)
    is_cluster = np.asarray(is_cluster, dtype=bool)
    groups = []
    for value in np.unique(group_id[is_cluster]):
        members = np.flatnonzero(is_cluster & (group_id == value))
        codes = _morton_codes(xyz[members])
        ordered = members[np.lexsort((members, codes))]
        chunks = [ordered[start:start + max_size] for start in range(0, len(ordered), max_size)]
        if len(chunks) > 1 and len(chunks[-1]) < min_size and len(chunks[-2]) + len(chunks[-1]) <= max_size:
            chunks[-2] = np.concatenate((chunks[-2], chunks[-1]))
            chunks.pop()
        groups.extend(chunks)
    groups.extend(np.asarray([index], dtype=np.int64) for index in np.flatnonzero(~is_cluster))
    groups.sort(key=lambda indices: (int(_morton_codes(xyz[indices[:1]])[0]), int(indices[0])))
    return groups


def _read_model(ply_path: str) -> Dict[str, np.ndarray]:
    vertex = PlyData.read(ply_path, mmap=True)["vertex"].data
    names = vertex.dtype.names
    rest_names = sorted((name for name in names if name.startswith("f_rest_")), key=lambda value: int(value.rsplit("_", 1)[1]))
    model = {
        "xyz": np.column_stack([np.asarray(vertex[name], dtype=np.float64) for name in ("x", "y", "z")]),
        "dc": np.column_stack([np.asarray(vertex[f"f_dc_{index}"], dtype=np.float64) for index in range(3)]),
        "rest": np.column_stack([np.asarray(vertex[name], dtype=np.float64) for name in rest_names]),
        "opacity": np.asarray(vertex["opacity"], dtype=np.float64)[:, None],
        "scale": np.column_stack([np.asarray(vertex[f"scale_{index}"], dtype=np.float64) for index in range(3)]),
        "rotation": _quat_normalize(np.column_stack([np.asarray(vertex[f"rot_{index}"], dtype=np.float64) for index in range(4)])),
    }
    if "spatial_group_id" in names and "spatial_is_cluster" in names:
        model["group_id"] = np.asarray(vertex["spatial_group_id"], dtype=np.int64)
        model["is_cluster"] = np.asarray(vertex["spatial_is_cluster"], dtype=np.float64) > 0.5
    if "compression_group_id" in names and "compression_is_representative" in names:
        model["compression_group_id"] = np.asarray(vertex["compression_group_id"], dtype=np.int64)
        model["compression_is_representative"] = np.asarray(
            vertex["compression_is_representative"], dtype=np.float64
        ) > 0.5
        model["compression_layout_active"] = (
            "compression_layout_active" in names
            and bool(np.asarray(vertex["compression_layout_active"]).all())
        )
    model["rest_count"] = len(rest_names)
    return model


def _write_ply(
    path, xyz, dc, rest, opacity, scale, rotation, group_id, is_cluster,
    compression_group_id=None, compression_is_representative=None,
    compression_layout_active=False,
):
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{index}" for index in range(3)]
    names += [f"f_rest_{index}" for index in range(rest.shape[1])]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += [f"rot_{index}" for index in range(4)]
    names += ["spatial_group_id", "spatial_is_cluster"]
    names += ["compression_group_id", "compression_is_representative"]
    names += ["compression_layout_active"]
    dtype = [(name, "f4") for name in names]
    normals = np.zeros_like(xyz)
    if compression_group_id is None:
        compression_group_id = group_id
    if compression_is_representative is None:
        compression_is_representative = np.zeros(len(xyz), dtype=bool)
    matrix = np.concatenate((
        xyz, normals, dc, rest, opacity, scale, rotation,
        group_id[:, None].astype(np.float64), is_cluster[:, None].astype(np.float64),
        compression_group_id[:, None].astype(np.float64),
        compression_is_representative[:, None].astype(np.float64),
        np.full((len(xyz), 1), float(compression_layout_active), dtype=np.float64),
    ), axis=1).astype(np.float32)
    elements = np.empty(len(xyz), dtype=dtype)
    elements[:] = list(map(tuple, matrix))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def restore_side_information(header, model_path):
    """Restore render-relevant non-PLY model files embedded in the stream."""
    side_information = header.get("side_information", {})
    os.makedirs(model_path, exist_ok=True)
    cfg_args = side_information.get("cfg_args")
    if cfg_args is not None:
        with open(os.path.join(model_path, "cfg_args"), "w", encoding="utf-8") as handle:
            handle.write(cfg_args)
    exposure = side_information.get("exposure")
    if exposure is not None:
        with open(os.path.join(model_path, "exposure.json"), "w", encoding="utf-8") as handle:
            json.dump(exposure, handle, indent=2, sort_keys=True)
