"""Portable RRGS3 learned-codebook bitstream.

The file contains every dependency required to reconstruct an ordinary 3DGS
PLY: hierarchy lengths, physically pruned masks, shrunk FP16 codebooks, rANS
index streams, root values and uniform uint8 opacity.  No training repository
state or neural renderer modification is needed by the decoder.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct

import numpy as np
import torch

from utils.rr_codec import (
    _quat_exp, _quat_multiply, _quat_normalize, _quat_to_matrix,
    _read_model, _write_ply,
)
from utils.rr_paper_codec import (
    _StreamWriter, _read_stream, hierarchy_from_qat_state,
)
from utils.rr_ecvq import (
    RRGS3QAT,
    RRGS3_FP16_SAFE,
    RRGS3_LOG_SCALE_MAX,
    RRGS3_LOG_SCALE_MIN,
    scene_scale_floor_from_extent,
)


MAGIC_V3 = b"RRGS3\x00"


def _scene_scale_floor_np(xyz):
    xyz = np.asarray(xyz)
    if xyz.size == 0:
        return scene_scale_floor_from_extent(1.0)
    extent = max(float((xyz.max(axis=0) - xyz.min(axis=0)).max()), 1e-8)
    return scene_scale_floor_from_extent(extent)


def _scale_denominator_np(log_scale, scale_floor):
    return np.maximum(
        np.exp(np.clip(log_scale, RRGS3_LOG_SCALE_MIN, RRGS3_LOG_SCALE_MAX)),
        float(scale_floor),
    )


def resolve_local_scale_floor(header, xyz):
    """Header floor if present and valid; otherwise the new extent/2^14 formula.

    Missing fields must not fall back to the exploding 1e-8 denom.
    """
    value = None if header is None else header.get("local_scale_floor")
    if value is not None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = None
        if value is not None and np.isfinite(value) and value > 0.0:
            return value
    return _scene_scale_floor_np(xyz)


def resolve_xyz_normalizers(header):
    """Return the two level scalars for new streams, or None for legacy ones."""
    if not header or header.get("xyz_normalization") != "level_max_abs_v1":
        return None
    values = np.asarray(header.get("xyz_normalizers", []), dtype=np.float32).reshape(-1)
    if values.shape != (2,) or not np.isfinite(values).all() or bool((values <= 0).any()):
        raise ValueError("invalid RRGS3 xyz normalizers")
    return values


def _numpy_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {key: _numpy_state(item) for key, item in value.items()}
    return value


def _sh_pattern(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    return mask[:, 0] | (mask[:, 1] << 1) | (mask[:, 2] << 2)


def _encode_vq_stream(writer, name, symbols, quantizer_state, dimension):
    symbols = np.asarray(symbols, dtype=np.int64).reshape(-1)
    full_codebook = np.asarray(quantizer_state["codebook"], dtype=np.float16)
    if full_codebook.ndim != 2 or full_codebook.shape[1] != dimension:
        raise ValueError("RRGS3 codebook dimension mismatch for {}".format(name))
    if len(symbols):
        if int(symbols.min()) < 0 or int(symbols.max()) >= len(full_codebook):
            raise ValueError("RRGS3 cached index outside codebook for {}".format(name))
        used = np.unique(symbols)
        remapped = np.searchsorted(used, symbols).astype(np.int32)
        codebook = full_codebook[used]
    else:
        remapped = np.empty(0, dtype=np.int32)
        codebook = np.zeros((1, dimension), dtype=np.float16)
    writer.raw(name + "_codebook", codebook)
    writer.categorical(name + "_index", remapped, alphabet=len(codebook))


def _decode_vq_stream(header, payload, name, count, dimension):
    codebook = _read_stream(name + "_codebook", header, payload).astype(np.float32)
    index = _read_stream(name + "_index", header, payload).astype(np.int64)
    if codebook.ndim != 2 or codebook.shape[1] != dimension or len(index) != count:
        raise ValueError("invalid RRGS3 VQ stream {}".format(name))
    if len(index) and (int(index.min()) < 0 or int(index.max()) >= len(codebook)):
        raise ValueError("invalid RRGS3 VQ index {}".format(name))
    return codebook[index]


@torch.no_grad()
def compress_ply_v3(ply_path, bitstream_path, state, side_information=None):
    if state is None or state.get("format") != "rrgs3":
        raise ValueError("RRGS3 encoding requires rr_v3_state.pt")
    model = _read_model(ply_path)
    source_n = len(model["xyz"])
    parents_original = np.asarray(_numpy_state(state["parents"]), dtype=np.int64)
    kinds_original = np.asarray(_numpy_state(state["kinds"]), dtype=np.int64)
    if parents_original.shape != (source_n,) or kinds_original.shape != (source_n,):
        raise ValueError("RRGS3 state/PLY Gaussian count mismatch")

    # Re-run the cached final proxy on CPU.  This is deliberately assignment
    # free: if a cache is missing, ECVQ raises through the expensive nearest
    # path rather than silently exporting a different model.
    module = RRGS3QAT.from_state(state, torch.device("cpu")).eval()
    rest_tensor = torch.from_numpy(
        model["rest"].astype(np.float32).reshape(source_n, 15, 3)
    )
    result = module(
        torch.from_numpy(model["xyz"].astype(np.float32)),
        torch.from_numpy(model["scale"].astype(np.float32)),
        torch.from_numpy(model["rotation"].astype(np.float32)),
        torch.from_numpy(model["dc"].astype(np.float32)).unsqueeze(1),
        rest_tensor,
        torch.from_numpy(model["opacity"].astype(np.float32)),
        update_index=False, rate_constrained=True, estimate_rate=False,
    )
    proxy = {key: value.detach().cpu().numpy() for key, value in result["proxy"].items()}
    direct_streams = {
        key: value.detach().cpu().numpy()
        for key, value in result.get("direct_streams", {}).items()
    }

    gs_probability = torch.sigmoid(module.gs_mask).cpu().numpy()
    group = module.group_gates()
    group_keep = group["point_gate"].detach().cpu().numpy() > 0.5
    point_keep = gs_probability > float(module.config.mask_threshold)
    point_keep[kinds_original <= 1] = True
    keep = group_keep & point_keep
    selected = np.flatnonzero(keep)
    if not len(selected):
        raise ValueError("RRGS3 mask removed every Gaussian")
    inverse = np.full(source_n, -1, dtype=np.int64)
    inverse[selected] = np.arange(len(selected))
    reduced_parents = parents_original[selected].copy()
    child = reduced_parents >= 0
    reduced_parents[child] = inverse[reduced_parents[child]]
    if bool((reduced_parents[child] < 0).any()):
        raise ValueError("RRGS3 Gaussian mask removed a required parent")
    reduced_state = {"parents": reduced_parents, "kinds": kinds_original[selected]}
    hierarchy = hierarchy_from_qat_state(reduced_state, len(selected))
    canonical_original = selected[hierarchy["order"]]
    parents = hierarchy["parents"]
    kinds = hierarchy["kinds"].astype(np.int64)
    roots = kinds == 0
    reps = kinds == 1
    members = kinds == 2

    sh_active_original = (
        torch.sigmoid(module.sh_mask).cpu().numpy()
        > float(module.config.mask_threshold)
    )
    sh_active = sh_active_original[canonical_original]
    writer = _StreamWriter()
    writer.raw("leaf_lengths", hierarchy["leaf_lengths"])
    writer.raw("super_lengths", hierarchy["super_lengths"])
    writer.categorical("sh_mask", _sh_pattern(sh_active), alphabet=8)
    if module.uses_group_xyz_normalization:
        source_super = module.super_ids[
            torch.from_numpy(canonical_original[roots]).to(module.super_ids.device)
        ].cpu().numpy()
        # rep_canonical maps leaf order to the representative's canonical row.
        root_flags = np.zeros(len(hierarchy["leaf_lengths"]), dtype=bool)
        cursor = 0
        for amount in hierarchy["super_lengths"]:
            root_flags[cursor] = True
            cursor += int(amount)
        rep_canonical = np.empty(len(root_flags), dtype=np.int64)
        rep_canonical[root_flags] = np.arange(int(roots.sum()))
        rep_canonical[~root_flags] = np.arange(
            int(roots.sum()), len(root_flags)
        )
        source_leaf = module.leaf_ids[
            torch.from_numpy(canonical_original[rep_canonical]).to(
                module.leaf_ids.device
            )
        ].cpu().numpy()
        writer.raw(
            "rep_xyz_scale",
            module.rep_xyz_scales.cpu().numpy()[source_super].astype(np.float32),
        )
        writer.raw(
            "member_xyz_scale",
            module.member_xyz_scales.cpu().numpy()[source_leaf].astype(np.float32),
        )

    xyz = proxy["xyz"][canonical_original]
    if "log_scale" in proxy:
        scale = np.asarray(proxy["log_scale"][canonical_original], dtype=np.float32)
    else:
        scale = np.log(np.maximum(proxy["scaling"][canonical_original], 1e-30))
    rotation = proxy["rotation"][canonical_original]
    dc = proxy["features_dc"][canonical_original, 0, :]
    rest = proxy["features_rest"][canonical_original].reshape(len(selected), 45)
    writer.raw("root_xyz", xyz[roots].astype(np.float32))
    writer.raw("root_scale", scale[roots].astype(np.float32))
    writer.raw("root_rotation", rotation[roots].astype(np.float32))
    writer.raw("root_dc", dc[roots].astype(np.float16))
    writer.raw("root_rest", rest[roots].astype(np.float16))

    opacity_min = float(result["opacity_min"].item())
    opacity_step = float(result["opacity_step"].item())
    retained_opacity = model["opacity"][canonical_original, 0]
    opacity_index = np.clip(
        np.rint((retained_opacity - opacity_min) / opacity_step), 0, 255
    ).astype(np.int32)
    writer.categorical("opacity", opacity_index, alphabet=256)

    state_np = _numpy_state(state)
    full_indices = {}
    for prefix, kind_value in (("rep", 1), ("member", 2)):
        original_kind = np.flatnonzero(kinds_original == kind_value)
        canonical_kind = np.flatnonzero(kinds == kind_value)
        for attr, dimension in RRGS3QAT.ATTR_DIMS.items():
            key = prefix + "_" + attr
            if attr == "xyz" and module.xyz_coding == "fp16_residual_v1":
                values = np.asarray(direct_streams[key], dtype=np.float32)
                if values.shape != (len(original_kind), dimension):
                    raise ValueError("RRGS3 direct XYZ stream mismatch")
                mapping = np.zeros((source_n, dimension), dtype=np.float32)
                mapping[original_kind] = values
                writer.raw(
                    key + "_fp16",
                    mapping[canonical_original[canonical_kind]].astype(np.float16),
                )
                continue
            cache = np.asarray(
                state_np["quantizers"][key].get("index_cache", []), dtype=np.int64
            ).reshape(-1)
            if len(cache) != len(original_kind):
                raise ValueError("RRGS3 final index cache missing for {}".format(key))
            mapping = np.full(source_n, -1, dtype=np.int64)
            mapping[original_kind] = cache
            symbols = mapping[canonical_original[canonical_kind]]
            if attr.startswith("sh"):
                symbols = symbols[sh_active[canonical_kind, int(attr[-1]) - 1]]
            full_indices[key] = symbols
            _encode_vq_stream(
                writer, key, symbols, state_np["quantizers"][key], dimension
            )

    payload = writer.finish()
    header = {
        "format": "rrgs3",
        "version": 3,
        "entropy_backend": "rans16-static-learned-ecvq",
        "n_gaussians": int(len(selected)),
        "source_gaussians": int(source_n),
        "n_pruned": int(source_n - len(selected)),
        "n_leaf_groups": int(len(hierarchy["leaf_lengths"])),
        "n_super_groups": int(len(hierarchy["super_lengths"])),
        "source_leaf_groups": int(module.leaf_mask.numel()),
        "source_supergroups": int(module.super_mask.numel()),
        "n_group_pruned": int((~group_keep).sum()),
        "n_group_pruned_gaussians": int((~group_keep).sum()),
        "n_pruned_leaf_groups": int(
            module.leaf_mask.numel() - len(hierarchy["leaf_lengths"])
        ),
        "n_pruned_supergroups": int(
            module.super_mask.numel() - len(hierarchy["super_lengths"])
        ),
        "rest_count": 45,
        "opacity_min": opacity_min,
        "opacity_step": opacity_step,
        "mask_threshold": float(module.config.mask_threshold),
        "streams": writer.metadata,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "qat_state_used": True,
        "codebook_shrink": True,
        "local_scale_floor": float(module.scale_floor.item())
        if float(module.scale_floor.item()) > 0.0
        else _scene_scale_floor_np(proxy["xyz"]),
        "xyz_normalization": (
            "group_max_abs_v1" if module.uses_group_xyz_normalization
            else (
                "level_max_abs_v1" if module.uses_level_xyz_normalization
                else "parent_scale_legacy"
            )
        ),
        "xyz_normalizers": (
            [float(value) for value in module.xyz_normalizers.tolist()]
            if module.uses_level_xyz_normalization else []
        ),
        "xyz_coding": module.xyz_coding,
    }
    if side_information:
        header["side_information"] = side_information
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(bitstream_path)), exist_ok=True)
    with open(bitstream_path, "wb") as handle:
        handle.write(MAGIC_V3)
        handle.write(struct.pack("<I", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)
    result_header = dict(header)
    result_header["bitstream_bytes"] = os.path.getsize(bitstream_path)
    result_header["source_ply_bytes"] = os.path.getsize(ply_path)
    result_header["compression_ratio"] = result_header["bitstream_bytes"] / max(result_header["source_ply_bytes"], 1)
    result_header["bits_per_gaussian"] = 8.0 * result_header["bitstream_bytes"] / max(len(selected), 1)
    result_header["component_bytes"] = {
        name: int(info["length"] + info.get("tail_length", 0))
        for name, info in writer.metadata.items()
    }
    result_header["component_bytes"]["__container_header__"] = len(MAGIC_V3) + 4 + len(header_bytes)
    return result_header


def _read_v3(bitstream_path):
    with open(bitstream_path, "rb") as handle:
        if handle.read(len(MAGIC_V3)) != MAGIC_V3:
            raise ValueError("not an RRGS3 bitstream")
        raw_length = handle.read(4)
        if len(raw_length) != 4:
            raise ValueError("truncated RRGS3 header")
        header_length = struct.unpack("<I", raw_length)[0]
        header_raw = handle.read(header_length)
        if len(header_raw) != header_length:
            raise ValueError("truncated RRGS3 header")
        header = json.loads(header_raw.decode("utf-8"))
        payload = handle.read()
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise ValueError("RRGS3 payload checksum mismatch")
    return header, payload


def decompress_to_ply_v3(bitstream_path, ply_path):
    header, payload = _read_v3(bitstream_path)
    n = int(header["n_gaussians"])
    leaf_lengths = _read_stream("leaf_lengths", header, payload).astype(np.int64)
    super_lengths = _read_stream("super_lengths", header, payload).astype(np.int64)
    if int(leaf_lengths.sum()) != n or int(super_lengths.sum()) != len(leaf_lengths):
        raise ValueError("RRGS3 hierarchy lengths are inconsistent")
    n_roots = len(super_lengths)
    n_reps = len(leaf_lengths)
    kinds = np.concatenate((
        np.zeros(n_roots, dtype=np.uint8),
        np.ones(n_reps - n_roots, dtype=np.uint8),
        np.full(n - n_reps, 2, dtype=np.uint8),
    ))
    root_flags = np.zeros(n_reps, dtype=bool)
    root_leaf = np.zeros(n_reps, dtype=np.int64)
    cursor = 0
    for amount in super_lengths:
        root_flags[cursor] = True
        root_leaf[cursor:cursor + amount] = cursor
        cursor += amount
    rep_canonical = np.empty(n_reps, dtype=np.int64)
    rep_canonical[root_flags] = np.arange(n_roots)
    rep_canonical[~root_flags] = np.arange(n_roots, n_reps)
    parents = np.full(n, -1, dtype=np.int64)
    parents[rep_canonical[~root_flags]] = rep_canonical[root_leaf[~root_flags]]
    super_id = np.empty(n, dtype=np.int64)
    root_indices = rep_canonical[root_flags]
    super_id[root_indices] = np.arange(n_roots)
    nonroot_indices = rep_canonical[~root_flags]
    super_id[nonroot_indices] = super_id[parents[nonroot_indices]]
    group_id = np.empty(n, dtype=np.int64)
    group_id[rep_canonical] = np.arange(n_reps)
    is_rep = np.zeros(n, dtype=bool)
    is_rep[rep_canonical] = True
    member_cursor = n_reps
    for leaf, length in enumerate(leaf_lengths):
        amount = int(length) - 1
        parents[member_cursor:member_cursor + amount] = rep_canonical[leaf]
        group_id[member_cursor:member_cursor + amount] = leaf
        super_id[member_cursor:member_cursor + amount] = super_id[
            rep_canonical[leaf]
        ]
        member_cursor += amount

    roots = kinds == 0
    sh_pattern = _read_stream("sh_mask", header, payload).astype(np.uint8)
    if len(sh_pattern) != n:
        raise ValueError("invalid RRGS3 SH mask")
    sh_active = np.column_stack(tuple((sh_pattern & (1 << bit)) != 0 for bit in range(3)))
    xyz = np.empty((n, 3), dtype=np.float32)
    scale = np.empty((n, 3), dtype=np.float32)
    rotation = np.empty((n, 4), dtype=np.float32)
    dc = np.empty((n, 3), dtype=np.float32)
    rest = np.zeros((n, 45), dtype=np.float32)
    xyz[roots] = _read_stream("root_xyz", header, payload)
    scale[roots] = _read_stream("root_scale", header, payload)
    rotation[roots] = _quat_normalize(_read_stream("root_rotation", header, payload))
    dc[roots] = _read_stream("root_dc", header, payload)
    rest[roots] = _read_stream("root_rest", header, payload)
    local_scale_floor = resolve_local_scale_floor(header, xyz[roots])
    xyz_normalizers = resolve_xyz_normalizers(header)
    group_xyz_scales = None
    if header.get("xyz_normalization") == "group_max_abs_v1":
        rep_scale = _read_stream(
            "rep_xyz_scale", header, payload
        ).astype(np.float32).reshape(-1)
        member_scale = _read_stream(
            "member_xyz_scale", header, payload
        ).astype(np.float32).reshape(-1)
        if (
            rep_scale.shape != (n_roots,)
            or member_scale.shape != (n_reps,)
            or not np.isfinite(rep_scale).all()
            or not np.isfinite(member_scale).all()
            or bool((rep_scale <= 0).any())
            or bool((member_scale <= 0).any())
        ):
            raise ValueError("invalid RRGS3 group xyz scales")
        group_xyz_scales = (rep_scale, member_scale)

    decoded_vq = {}
    xyz_coding = header.get("xyz_coding", "ecvq")
    for prefix, kind_value in (("rep", 1), ("member", 2)):
        idx = np.flatnonzero(kinds == kind_value)
        for attr, dimension in RRGS3QAT.ATTR_DIMS.items():
            key = prefix + "_" + attr
            count = len(idx)
            if attr.startswith("sh"):
                count = int(sh_active[idx, int(attr[-1]) - 1].sum())
            if attr == "xyz" and xyz_coding == "fp16_residual_v1":
                values = _read_stream(
                    key + "_fp16", header, payload
                ).astype(np.float32)
                if values.shape != (count, dimension):
                    raise ValueError("invalid RRGS3 direct XYZ stream")
                decoded_vq[key] = values
            else:
                decoded_vq[key] = _decode_vq_stream(
                    header, payload, key, count, dimension
                )

    for kind_value, prefix in ((1, "rep"), (2, "member")):
        indices = np.flatnonzero(kinds == kind_value)
        p = parents[indices]
        residual = np.clip(
            np.nan_to_num(
                decoded_vq[prefix + "_xyz"],
                nan=0.0, posinf=RRGS3_FP16_SAFE, neginf=-RRGS3_FP16_SAFE,
            ),
            -RRGS3_FP16_SAFE, RRGS3_FP16_SAFE,
        )
        if group_xyz_scales is not None:
            denominator = (
                group_xyz_scales[0][super_id[indices]]
                if prefix == "rep"
                else group_xyz_scales[1][group_id[indices]]
            )[:, None]
        elif xyz_normalizers is None:
            denominator = _scale_denominator_np(scale[p], local_scale_floor)
        else:
            denominator = float(xyz_normalizers[0 if prefix == "rep" else 1])
        local = residual * denominator
        xyz[indices] = (
            local[:, None, :] @ _quat_to_matrix(rotation[p]).transpose(0, 2, 1)
        )[:, 0, :] + xyz[p]
        scale[indices] = scale[p] + decoded_vq[prefix + "_scale"]
        rotation[indices] = _quat_normalize(_quat_multiply(
            rotation[p], _quat_exp(decoded_vq[prefix + "_rotation"])
        ))
        dc[indices] = dc[p] + decoded_vq[prefix + "_dc"]
        for block, lo, hi in ((1, 0, 9), (2, 9, 24), (3, 24, 45)):
            active = sh_active[indices, block - 1]
            if bool(active.any()):
                rest[indices[active], lo:hi] = (
                    rest[p[active], lo:hi]
                    + decoded_vq[prefix + "_sh{}".format(block)]
                )

    opacity_index = _read_stream("opacity", header, payload).astype(np.float32)
    opacity = (
        float(header["opacity_min"]) + opacity_index * float(header["opacity_step"])
    )[:, None]
    _write_ply(
        ply_path, xyz, dc, rest, opacity, scale, rotation,
        group_id, np.ones(n, dtype=bool), group_id, is_rep, True,
    )
    return header


def inspect_v3(bitstream_path):
    header, payload = _read_v3(bitstream_path)
    components = {
        name: int(info["length"] + info.get("tail_length", 0))
        for name, info in header["streams"].items()
    }
    components["__container_header__"] = os.path.getsize(bitstream_path) - len(payload)
    return {
        "version": 3,
        "n_gaussians": header["n_gaussians"],
        "n_pruned": header["n_pruned"],
        "payload_bytes": len(payload),
        "bitstream_bytes": os.path.getsize(bitstream_path),
        "bits_per_gaussian": 8.0 * os.path.getsize(bitstream_path) / max(int(header["n_gaussians"]), 1),
        "component_bytes": dict(sorted(components.items(), key=lambda item: -item[1])),
    }
