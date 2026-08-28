"""Representative--Residual codec for explicit 3D Gaussian PLY models.

The format is self-contained and counts every header/table byte. Geometry uses
group-relative transforms; appearance is independently quantized in v1. The
entropy backend is deterministic DEFLATE so the codec works in the stock
change-splatting environment without an external binary dependency.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from plyfile import PlyData, PlyElement


MAGIC = b"RRGS1\x00"


@dataclass(frozen=True)
class QuantizationConfig:
    xyz_absolute_bits: int = 20
    xyz_residual_step: float = 2.0 ** -14
    scale_step: float = 1e-4
    rotation_step: float = 1e-5
    opacity_step: float = 1e-4
    feature_step: float = 1e-4
    codec_group_min_size: int = 8
    codec_group_max_size: int = 32
    compression_level: int = 9
    grouping_mode: str = "representative_residual"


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


def _quantize(values: np.ndarray, step: float) -> np.ndarray:
    if not np.isfinite(step) or step <= 0:
        raise ValueError("quantization step must be positive and finite")
    result = np.rint(np.asarray(values, dtype=np.float64) / step)
    if result.size and (result.min() < np.iinfo(np.int32).min or result.max() > np.iinfo(np.int32).max):
        raise OverflowError("quantized value does not fit int32")
    return result.astype(np.int32)


def _dequantize(values: np.ndarray, step: float) -> np.ndarray:
    return values.astype(np.float64) * float(step)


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
    if "geometry_group_id" in names and "geometry_is_cluster" in names:
        model["group_id"] = np.asarray(vertex["geometry_group_id"], dtype=np.int64)
        model["is_cluster"] = np.asarray(vertex["geometry_is_cluster"], dtype=np.float64) > 0.5
    if "rr_group_id" in names and "rr_is_representative" in names:
        model["rr_group_id"] = np.asarray(vertex["rr_group_id"], dtype=np.int64)
        model["rr_is_representative"] = np.asarray(
            vertex["rr_is_representative"], dtype=np.float64
        ) > 0.5
        model["rr_layout_active"] = (
            "rr_layout_active" in names
            and bool(np.asarray(vertex["rr_layout_active"]).all())
        )
    model["rest_count"] = len(rest_names)
    return model


def _pack_streams(streams: Dict[str, np.ndarray], level: int):
    payload_parts = []
    metadata = {}
    offset = 0
    for name, array in streams.items():
        contiguous = np.ascontiguousarray(array)
        compressed = zlib.compress(contiguous.tobytes(), level=level)
        metadata[name] = {
            "offset": offset,
            "length": len(compressed),
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
            "raw_bytes": int(contiguous.nbytes),
        }
        payload_parts.append(compressed)
        offset += len(compressed)
    return metadata, b"".join(payload_parts)


def _unpack_streams(header, payload):
    streams = {}
    for name, info in header["streams"].items():
        start = int(info["offset"])
        end = start + int(info["length"])
        raw = zlib.decompress(payload[start:end])
        array = np.frombuffer(raw, dtype=np.dtype(info["dtype"]))
        streams[name] = array.reshape(info["shape"]).copy()
    return streams


def compress_ply(
    ply_path: str,
    bitstream_path: str,
    config: QuantizationConfig = QuantizationConfig(),
    side_information=None,
):
    model = _read_model(ply_path)
    xyz, scale, rotation, dc = model["xyz"], model["scale"], model["rotation"], model["dc"]
    use_frozen_rr = False
    if config.grouping_mode == "singleton":
        groups = [np.asarray([index], dtype=np.int64) for index in range(len(xyz))]
    elif config.grouping_mode == "morton":
        groups = build_codec_groups(
            xyz, None, None, config.codec_group_min_size, config.codec_group_max_size,
        )
    elif config.grouping_mode == "representative_residual":
        if (
            model.get("rr_layout_active", False)
            and "rr_group_id" in model
            and "rr_is_representative" in model
        ):
            use_frozen_rr = True
            groups = [
                np.flatnonzero(model["rr_group_id"] == value).astype(np.int64)
                for value in np.unique(model["rr_group_id"])
            ]
        else:
            groups = build_codec_groups(
                xyz, model.get("group_id"), model.get("is_cluster"),
                config.codec_group_min_size, config.codec_group_max_size,
            )
    else:
        raise ValueError(f"unknown grouping mode: {config.grouping_mode}")
    ordered_groups = []
    for group in groups:
        marked = np.empty(0, dtype=np.int64)
        if use_frozen_rr:
            marked = group[model["rr_is_representative"][group]]
        representative = (
            int(marked[0]) if len(marked) == 1
            else robust_representative(group, xyz, scale, rotation, dc)
        )
        rest = group[group != representative]
        if len(rest):
            codes = _morton_codes(xyz[rest])
            rest = rest[np.lexsort((rest, codes))]
        ordered_groups.append(np.concatenate(([representative], rest)).astype(np.int64))
    order = np.concatenate(ordered_groups) if ordered_groups else np.empty(0, dtype=np.int64)
    lengths = np.asarray([len(group) for group in ordered_groups], dtype=np.uint16)
    rep_indices = np.cumsum(np.concatenate(([0], lengths[:-1].astype(np.int64))))
    member_mask = np.ones(len(order), dtype=bool)
    member_mask[rep_indices] = False
    member_indices = np.flatnonzero(member_mask)

    ordered_xyz = xyz[order]
    ordered_scale = scale[order]
    ordered_rotation = rotation[order]
    representatives_xyz = ordered_xyz[rep_indices]
    representatives_scale = ordered_scale[rep_indices]
    representatives_rotation = ordered_rotation[rep_indices]
    bbox_min = xyz.min(0) if len(xyz) else np.zeros(3)
    bbox_max = xyz.max(0) if len(xyz) else np.ones(3)
    scene_extent = max(float((bbox_max - bbox_min).max()), 1e-8)
    xyz_abs_step = scene_extent / float((1 << config.xyz_absolute_bits) - 1)
    # Needle Gaussians can have scales many orders below the scene extent.
    # Capping the local-frame denominator keeps normalized residuals finite and
    # is explicitly signalled so decoding remains exact with respect to quantization.
    local_scale_floor = scene_extent / float(1 << 16)

    member_xyz_residual = []
    member_scale_residual = []
    member_rotation_residual = []
    for group_number, group in enumerate(ordered_groups):
        if len(group) <= 1:
            continue
        start = int(rep_indices[group_number])
        member_slice = slice(start + 1, start + len(group))
        rep_rotation = representatives_rotation[group_number]
        matrix = _quat_to_matrix(rep_rotation)
        relative_xyz = (ordered_xyz[member_slice] - representatives_xyz[group_number]) @ matrix
        relative_xyz /= np.maximum(
            np.exp(representatives_scale[group_number]), local_scale_floor
        )[None, :]
        member_xyz_residual.append(relative_xyz)
        member_scale_residual.append(ordered_scale[member_slice] - representatives_scale[group_number])
        relative_q = _quat_multiply(
            np.broadcast_to(_quat_conjugate(rep_rotation), ordered_rotation[member_slice].shape),
            ordered_rotation[member_slice],
        )
        member_rotation_residual.append(_quat_log(relative_q))
    empty3 = np.empty((0, 3), dtype=np.float64)
    member_xyz_residual = np.concatenate(member_xyz_residual) if member_xyz_residual else empty3
    member_scale_residual = np.concatenate(member_scale_residual) if member_scale_residual else empty3
    member_rotation_residual = np.concatenate(member_rotation_residual) if member_rotation_residual else empty3

    streams = {
        "group_lengths": lengths,
        "rep_xyz": _quantize(representatives_xyz - bbox_min, xyz_abs_step),
        "member_xyz": _quantize(member_xyz_residual, config.xyz_residual_step),
        "rep_scale": _quantize(representatives_scale, config.scale_step),
        "member_scale": _quantize(member_scale_residual, config.scale_step),
        "rep_rotation": _quantize(representatives_rotation, config.rotation_step),
        "member_rotation": _quantize(member_rotation_residual, config.rotation_step),
        "dc": _quantize(model["dc"][order], config.feature_step),
        "rest": _quantize(model["rest"][order], config.feature_step),
        "opacity": _quantize(model["opacity"][order], config.opacity_step),
    }
    stream_metadata, payload = _pack_streams(streams, config.compression_level)
    header = {
        "format": "RepresentativeResidualGaussianSplatting",
        "version": 1,
        "entropy_backend": "zlib-deflate",
        "grouping_mode": config.grouping_mode,
        "n_gaussians": int(len(order)),
        "n_groups": int(len(lengths)),
        "rest_count": int(model["rest_count"]),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "local_scale_floor": local_scale_floor,
        "steps": {
            "xyz_absolute": xyz_abs_step,
            "xyz_residual": config.xyz_residual_step,
            "scale": config.scale_step,
            "rotation": config.rotation_step,
            "opacity": config.opacity_step,
            "feature": config.feature_step,
        },
        "streams": stream_metadata,
    }
    if side_information:
        header["side_information"] = side_information
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(bitstream_path)), exist_ok=True)
    with open(bitstream_path, "wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)
    header["bitstream_bytes"] = os.path.getsize(bitstream_path)
    header["source_ply_bytes"] = os.path.getsize(ply_path)
    header["compression_ratio"] = header["bitstream_bytes"] / max(header["source_ply_bytes"], 1)
    return header


def _write_ply(
    path, xyz, dc, rest, opacity, scale, rotation, group_id, is_cluster,
    rr_group_id=None, rr_is_representative=None,
    rr_layout_active=False,
):
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{index}" for index in range(3)]
    names += [f"f_rest_{index}" for index in range(rest.shape[1])]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += [f"rot_{index}" for index in range(4)]
    names += ["geometry_group_id", "geometry_is_cluster"]
    names += ["rr_group_id", "rr_is_representative"]
    names += ["rr_layout_active"]
    dtype = [(name, "f4") for name in names]
    normals = np.zeros_like(xyz)
    if rr_group_id is None:
        rr_group_id = group_id
    if rr_is_representative is None:
        rr_is_representative = np.zeros(len(xyz), dtype=bool)
    matrix = np.concatenate((
        xyz, normals, dc, rest, opacity, scale, rotation,
        group_id[:, None].astype(np.float64), is_cluster[:, None].astype(np.float64),
        rr_group_id[:, None].astype(np.float64),
        rr_is_representative[:, None].astype(np.float64),
        np.full((len(xyz), 1), float(rr_layout_active), dtype=np.float64),
    ), axis=1).astype(np.float32)
    elements = np.empty(len(xyz), dtype=dtype)
    elements[:] = list(map(tuple, matrix))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def decompress_to_ply(bitstream_path: str, ply_path: str):
    with open(bitstream_path, "rb") as handle:
        if handle.read(len(MAGIC)) != MAGIC:
            raise ValueError("not an RRGS bitstream")
        header_length_raw = handle.read(4)
        if len(header_length_raw) != 4:
            raise ValueError("truncated RRGS header")
        header_length = struct.unpack("<I", header_length_raw)[0]
        header = json.loads(handle.read(header_length).decode("utf-8"))
        payload = handle.read()
    streams = _unpack_streams(header, payload)
    lengths = streams["group_lengths"].astype(np.int64)
    if int(lengths.sum()) != int(header["n_gaussians"]):
        raise ValueError("group lengths do not cover the declared Gaussian count")
    rep_indices = np.cumsum(np.concatenate(([0], lengths[:-1])))
    n = int(lengths.sum())
    steps = header["steps"]
    bbox_min = np.asarray(header["bbox_min"], dtype=np.float64)
    local_scale_floor = float(header["local_scale_floor"])
    rep_xyz = _dequantize(streams["rep_xyz"], steps["xyz_absolute"]) + bbox_min
    member_xyz = _dequantize(streams["member_xyz"], steps["xyz_residual"])
    rep_scale = _dequantize(streams["rep_scale"], steps["scale"])
    member_scale = _dequantize(streams["member_scale"], steps["scale"])
    rep_rotation = _quat_normalize(_dequantize(streams["rep_rotation"], steps["rotation"]))
    member_rotation = _dequantize(streams["member_rotation"], steps["rotation"])
    xyz = np.empty((n, 3), dtype=np.float64)
    scale = np.empty((n, 3), dtype=np.float64)
    rotation = np.empty((n, 4), dtype=np.float64)
    group_id = np.empty(n, dtype=np.int64)
    rr_is_representative = np.zeros(n, dtype=bool)
    member_offset = 0
    start = 0
    for group, length in enumerate(lengths.tolist()):
        xyz[start] = rep_xyz[group]
        scale[start] = rep_scale[group]
        rotation[start] = rep_rotation[group]
        group_id[start:start + length] = group
        rr_is_representative[start] = True
        amount = length - 1
        if amount:
            member_slice = slice(member_offset, member_offset + amount)
            output_slice = slice(start + 1, start + length)
            matrix = _quat_to_matrix(rep_rotation[group])
            local = member_xyz[member_slice] * np.maximum(
                np.exp(rep_scale[group]), local_scale_floor
            )[None, :]
            xyz[output_slice] = local @ matrix.T + rep_xyz[group]
            scale[output_slice] = member_scale[member_slice] + rep_scale[group]
            relative_q = _quat_exp(member_rotation[member_slice])
            rotation[output_slice] = _quat_normalize(_quat_multiply(
                np.broadcast_to(rep_rotation[group], relative_q.shape), relative_q
            ))
            member_offset += amount
        start += length
    dc = _dequantize(streams["dc"], steps["feature"])
    rest = _dequantize(streams["rest"], steps["feature"])
    opacity = _dequantize(streams["opacity"], steps["opacity"])
    _write_ply(
        ply_path, xyz, dc, rest, opacity, scale, rotation, group_id,
        np.ones(n, dtype=bool), group_id, rr_is_representative, True,
    )
    return header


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
