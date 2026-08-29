"""Self-contained scene codec for explicit compressed 3D Gaussians.

The decoder reconstructs ordinary explicit 3D Gaussians.  No neural renderer or
anchor representation is required.  Every auxiliary table is part of the file.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import struct
import zlib

import numpy as np

from compression.rans import (
    decode_dynamic, decode_static, encode_dynamic, encode_static, pmf_to_cdf,
)
from compression.scene_io import (
    _morton_codes,
    _quat_conjugate,
    _quat_exp,
    _quat_log,
    _quat_multiply,
    _quat_normalize,
    _quat_to_matrix,
    _read_model,
    _write_ply,
    robust_representative,
)
from compression.entropy import (
    PayloadReader as _ClusterPayloadReader,
    causal_difference as _causal_difference,
    causal_restore as _causal_restore,
    static_int_candidate as _static_int_candidate,
)
from compression.causal_geometry_residuals import (
    geometry_hierarchy, normalize_geometry_state,
    quantize_geometry,
)


MAGIC = b"CRGS1\x00"


@dataclass(frozen=True)
class SceneCodecConfig:
    leaf_min_size: int = 8
    leaf_max_size: int = 32
    super_max_size: int = 32
    rvq_codebook_size: int = 256
    rvq_iterations: int = 6
    rvq_sample_size: int = 65536
    scalar_cap: int = 4095

    @property
    def values(self):
        return {
                "xyz_bits": 18, "xyz_residual_step": 2.0 ** -12,
                "scale_step": 2e-3, "rotation_step": 6e-3,
                "opacity_step": 2e-2, "dc_step": 1e-2,
                "sh_rank": 15, "rvq_stages": 4, "rvq_tolerance": 2e-3,
                "opacity_prune": 0.0,
        }

    def validate(self):
        if self.leaf_min_size < 1 or self.leaf_max_size < self.leaf_min_size:
            raise ValueError("invalid leaf group bounds")
        if self.leaf_max_size > 255 or self.super_max_size < 1 or self.super_max_size > 255:
            raise ValueError("CRGS1 group lengths must fit uint8")
        if self.rvq_codebook_size < 2 or self.rvq_codebook_size > 256:
            raise ValueError("RVQ codebook size must be in [2, 256]")


def _bounded_chunks(indices, min_size, max_size):
    chunks = [indices[start:start + max_size] for start in range(0, len(indices), max_size)]
    if len(chunks) > 1 and len(chunks[-1]) < min_size:
        chunks[-2] = np.concatenate((chunks[-2], chunks[-1]))
        chunks.pop()
    return chunks


def build_explicit_hierarchy(model, config):
    """Build two grouping levels whose nodes are all actual input Gaussians."""
    xyz, scale, rotation, dc = (
        model["xyz"], model["scale"], model["rotation"], model["dc"]
    )
    order = np.lexsort((np.arange(len(xyz)), _morton_codes(xyz)))
    leaves = _bounded_chunks(order, config.leaf_min_size, config.leaf_max_size)
    prepared = []
    for members in leaves:
        representative = robust_representative(members, xyz, scale, rotation, dc)
        rest = members[members != representative]
        if len(rest):
            rest = rest[np.lexsort((rest, _morton_codes(xyz[rest])))]
        prepared.append(np.concatenate(([representative], rest)).astype(np.int64))
    prepared.sort(key=lambda group: (int(_morton_codes(xyz[group[:1]])[0]), int(group[0])))

    # A supergroup root is one of its leaf representatives. Reorder leaves so
    # the root is implicit as the first representative in each supergroup.
    supergroups = _bounded_chunks(
        np.arange(len(prepared), dtype=np.int64), 1, config.super_max_size
    )
    reordered_leaves = []
    super_lengths = []
    for leaf_ids in supergroups:
        representatives = np.asarray([prepared[index][0] for index in leaf_ids], dtype=np.int64)
        root = robust_representative(representatives, xyz, scale, rotation, dc)
        root_local = int(np.flatnonzero(representatives == root)[0])
        local_order = np.concatenate((
            np.asarray([root_local]),
            np.delete(np.arange(len(leaf_ids)), root_local),
        ))
        reordered_leaves.extend(prepared[int(leaf_ids[index])] for index in local_order)
        super_lengths.append(len(leaf_ids))
    leaves = reordered_leaves

    leaf_lengths = np.asarray([len(group) for group in leaves], dtype=np.uint8)
    super_lengths = np.asarray(super_lengths, dtype=np.uint8)
    representatives = np.asarray([group[0] for group in leaves], dtype=np.int64)
    root_leaf = np.zeros(len(leaves), dtype=np.int64)
    root_flags = np.zeros(len(leaves), dtype=bool)
    start = 0
    for amount in super_lengths.astype(np.int64):
        root_leaf[start:start + amount] = start
        root_flags[start] = True
        start += amount
    root_original = representatives[root_flags]
    nonroot_original = representatives[~root_flags]
    member_original = np.concatenate([group[1:] for group in leaves]) if leaves else np.empty(0, dtype=np.int64)
    canonical_order = np.concatenate((root_original, nonroot_original, member_original))
    canonical_of_original = np.empty(len(xyz), dtype=np.int64)
    canonical_of_original[canonical_order] = np.arange(len(xyz))

    root_canonical_by_leaf = canonical_of_original[representatives[root_leaf]]
    rep_canonical_by_leaf = canonical_of_original[representatives]
    parents = np.full(len(xyz), -1, dtype=np.int64)
    kinds = np.full(len(xyz), 2, dtype=np.uint8)  # root=0, representative=1, member=2
    group_id = np.empty(len(xyz), dtype=np.int64)
    is_representative = np.zeros(len(xyz), dtype=bool)
    for leaf_id, group in enumerate(leaves):
        rep_canonical = rep_canonical_by_leaf[leaf_id]
        group_canonical = canonical_of_original[group]
        group_id[group_canonical] = leaf_id
        is_representative[rep_canonical] = True
        if root_flags[leaf_id]:
            kinds[rep_canonical] = 0
        else:
            kinds[rep_canonical] = 1
            parents[rep_canonical] = root_canonical_by_leaf[leaf_id]
        member_canonical = group_canonical[1:]
        parents[member_canonical] = rep_canonical
    if bool((parents[kinds != 0] < 0).any()) or len(np.unique(canonical_order)) != len(xyz):
        raise RuntimeError("invalid CRGS1 hierarchy")
    return {
        "order": canonical_order,
        "parents": parents,
        "kinds": kinds,
        "group_id": group_id,
        "is_representative": is_representative,
        "leaf_lengths": leaf_lengths,
        "super_lengths": super_lengths,
    }


def hierarchy_from_qat_state(state, n):
    """Recover deterministic coding order from a frozen QAT parent graph."""
    parents_original = np.asarray(state["parents"], dtype=np.int64)
    kinds_original = np.asarray(state["kinds"], dtype=np.int64)
    if parents_original.shape != (n,) or kinds_original.shape != (n,):
        raise ValueError("causal compression QAT hierarchy size mismatch")
    roots = np.flatnonzero(kinds_original == 0)
    leaves = []
    super_lengths = []
    for root in roots.tolist():
        representatives = np.flatnonzero(
            (kinds_original == 1) & (parents_original == root)
        )
        leaf_representatives = np.concatenate((np.asarray([root]), representatives))
        for representative in leaf_representatives.tolist():
            members = np.flatnonzero(
                (kinds_original == 2) & (parents_original == representative)
            )
            leaves.append(np.concatenate((np.asarray([representative]), members)))
        super_lengths.append(len(leaf_representatives))
    if sum(len(group) for group in leaves) != n:
        raise ValueError("causal compression QAT hierarchy does not cover every Gaussian")
    representatives = np.asarray([group[0] for group in leaves], dtype=np.int64)
    root_mask = kinds_original[representatives] == 0
    order = np.concatenate((
        representatives[root_mask], representatives[~root_mask],
        np.concatenate([group[1:] for group in leaves]),
    ))
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)
    parents = np.full(n, -1, dtype=np.int64)
    child_original = order[kinds_original[order] != 0]
    parents[inverse[child_original]] = inverse[parents_original[child_original]]
    group_id = np.empty(n, dtype=np.int64)
    is_representative = np.zeros(n, dtype=bool)
    for leaf, group in enumerate(leaves):
        canonical = inverse[group]
        group_id[canonical] = leaf
        is_representative[canonical[0]] = True
    return {
        "order": order,
        "parents": parents,
        "kinds": kinds_original[order].astype(np.uint8),
        "group_id": group_id,
        "is_representative": is_representative,
        "leaf_lengths": np.asarray([len(group) for group in leaves], dtype=np.uint8),
        "super_lengths": np.asarray(super_lengths, dtype=np.uint8),
    }


def _zigzag_encode(value):
    value = int(value)
    return (value << 1) ^ (value >> 63)


def _zigzag_decode(value):
    return (value >> 1) ^ -(value & 1)


def _varint_encode(values):
    output = bytearray()
    for value in values:
        unsigned = _zigzag_encode(value)
        while unsigned >= 0x80:
            output.append((unsigned & 0x7f) | 0x80)
            unsigned >>= 7
        output.append(unsigned)
    return bytes(output)


def _varint_decode(payload, count):
    values = np.empty(count, dtype=np.int64)
    offset = 0
    for index in range(count):
        shift = 0
        unsigned = 0
        while True:
            if offset >= len(payload) or shift > 63:
                raise ValueError("invalid CRGS1 varint tail")
            byte = payload[offset]
            offset += 1
            unsigned |= (byte & 0x7f) << shift
            if not byte & 0x80:
                break
            shift += 7
        values[index] = _zigzag_decode(unsigned)
    if offset != len(payload):
        raise ValueError("trailing CRGS1 varint bytes")
    return values


class _StreamWriter:
    def __init__(self):
        self.parts = []
        self.offset = 0
        self.metadata = {}

    def raw(self, name, array):
        array = np.ascontiguousarray(array)
        payload = array.tobytes()
        self.metadata[name] = {
            "kind": "raw", "offset": self.offset, "length": len(payload),
            "dtype": array.dtype.str, "shape": list(array.shape),
        }
        self.parts.append(payload)
        self.offset += len(payload)

    def categorical(self, name, symbols, alphabet=None):
        symbols = np.asarray(symbols, dtype=np.int32).reshape(-1)
        if alphabet is None:
            alphabet = int(symbols.max()) + 1 if len(symbols) else 1
        counts = np.bincount(symbols, minlength=alphabet)
        cdf = pmf_to_cdf(counts)
        encoded = encode_static(symbols, cdf)
        self.metadata[name] = {
            "kind": "categorical", "offset": self.offset, "length": len(encoded),
            "n": len(symbols), "cdf": cdf.astype(np.int64).tolist(),
        }
        self.parts.append(encoded)
        self.offset += len(encoded)

    def integers(self, name, values, cap):
        values = np.asarray(values, dtype=np.int64)
        flat = values.reshape(-1)
        escape = 2 * cap + 1
        in_range = (flat >= -cap) & (flat <= cap)
        symbols = np.where(in_range, flat + cap, escape).astype(np.int32)
        tails = _varint_encode(flat[~in_range].tolist())
        counts = np.bincount(symbols, minlength=escape + 1)
        cdf = pmf_to_cdf(counts)
        encoded = encode_static(symbols, cdf)
        self.metadata[name] = {
            "kind": "integers", "offset": self.offset, "length": len(encoded),
            "tail_offset": self.offset + len(encoded), "tail_length": len(tails),
            "n": len(symbols), "shape": list(values.shape), "cap": cap,
            "n_escape": int((~in_range).sum()), "cdf": cdf.astype(np.int64).tolist(),
        }
        self.parts.extend((encoded, tails))
        self.offset += len(encoded) + len(tails)

    def causal_static_integers(self, name, representative, causal, cap_limit):
        """Write the smaller V3 representative/previous-member transform."""
        representative_blob, representative_info = _static_int_candidate(
            np.asarray(representative, dtype=np.int32), int(cap_limit)
        )
        causal_blob, causal_info = _static_int_candidate(
            np.asarray(causal, dtype=np.int32), int(cap_limit)
        )
        if len(causal_blob) < len(representative_blob):
            blob, info, predictor = causal_blob, causal_info, "previous_member"
        else:
            blob, info, predictor = (
                representative_blob, representative_info, "representative"
            )
        self.metadata[name] = {
            "kind": "static_int", "offset": self.offset,
            "length": len(blob), "predictor": predictor, **info,
        }
        self.parts.append(blob)
        self.offset += len(blob)

    def static_integers(self, name, values, cap_limit):
        blob, info = _static_int_candidate(
            np.asarray(values, dtype=np.int32), int(cap_limit)
        )
        self.metadata[name] = {
            "kind": "static_int", "offset": self.offset,
            "length": len(blob), **info,
        }
        self.parts.append(blob)
        self.offset += len(blob)

    def dynamic_context(
        self, name, symbols, prediction, kind, weights, stages, alphabet,
        stage, chunk_size=2048,
    ):
        """Encode causal categorical probabilities with bounded host memory."""
        symbols = np.asarray(symbols, dtype=np.int32).reshape(-1)
        prediction = np.asarray(prediction, dtype=np.float32)
        if len(symbols) != len(prediction):
            raise ValueError("CRGS1 context/symbol count mismatch")
        parts = []
        chunk_lengths = []
        starts = list(range(0, len(symbols), chunk_size)) or [0]
        for start in starts:
            end = min(start + chunk_size, len(symbols))
            logits = _context_logits(
                prediction[start:end], kind, weights, stages, alphabet
            )[:, stage, :]
            encoded = encode_dynamic(symbols[start:end], logits_to_cdfs(logits))
            parts.append(encoded)
            chunk_lengths.append(len(encoded))
        encoded = b"".join(parts)
        self.metadata[name] = {
            "kind": "dynamic_context", "offset": self.offset,
            "length": len(encoded), "n": len(symbols),
            "alphabet": int(alphabet), "context_kind": int(kind),
            "context_stage": int(stage), "context_stages": int(stages),
            "chunk_size": int(chunk_size), "chunk_lengths": chunk_lengths,
        }
        self.parts.append(encoded)
        self.offset += len(encoded)

    def finish(self):
        return b"".join(self.parts)


def _read_stream(name, header, payload, dynamic_context=None):
    info = header["streams"][name]
    start = int(info["offset"])
    end = start + int(info["length"])
    if start < 0 or end > len(payload):
        raise ValueError("CRGS1 stream outside payload")
    if info["kind"] == "raw":
        raw = payload[start:end]
        expected = int(np.prod(info["shape"])) * np.dtype(info["dtype"]).itemsize
        if len(raw) != expected:
            raise ValueError("invalid raw CRGS1 stream length")
        return np.frombuffer(raw, dtype=np.dtype(info["dtype"])).reshape(info["shape"]).copy()
    if info["kind"] == "static_int":
        return _ClusterPayloadReader(header["streams"], payload).static_int(name)
    if info["kind"] == "dynamic_context":
        if dynamic_context is None:
            raise ValueError("dynamic CRGS1 stream requires causal context")
        prediction, kind, weights, stages, alphabet, stage = dynamic_context
        prediction = np.asarray(prediction, dtype=np.float32)
        if (
            len(prediction) != int(info["n"])
            or int(kind) != int(info["context_kind"])
            or int(stage) != int(info["context_stage"])
            or int(stages) != int(info["context_stages"])
            or int(alphabet) != int(info["alphabet"])
        ):
            raise ValueError("dynamic CRGS1 context metadata mismatch")
        chunk_size = int(info["chunk_size"])
        chunk_lengths = [int(value) for value in info["chunk_lengths"]]
        expected_chunks = max(1, (len(prediction) + chunk_size - 1) // chunk_size)
        if chunk_size < 1 or len(chunk_lengths) != expected_chunks:
            raise ValueError("invalid dynamic CRGS1 chunk table")
        output = []
        chunk_offset = start
        for chunk_index, length in enumerate(chunk_lengths):
            block_start = chunk_index * chunk_size
            block_end = min(block_start + chunk_size, len(prediction))
            logits = _context_logits(
                prediction[block_start:block_end], kind, weights, stages, alphabet
            )[:, stage, :]
            cdfs = logits_to_cdfs(logits)
            chunk_end = chunk_offset + length
            if length < 4 or chunk_end > end:
                raise ValueError("invalid dynamic CRGS1 chunk length")
            output.append(decode_dynamic(payload[chunk_offset:chunk_end], cdfs))
            chunk_offset = chunk_end
        if chunk_offset != end:
            raise ValueError("dynamic CRGS1 chunk table does not cover stream")
        return np.concatenate(output) if output else np.empty(0, dtype=np.int32)
    cdf = np.asarray(info["cdf"], dtype=np.int32)
    symbols = decode_static(payload[start:end], cdf, int(info["n"]))
    if info["kind"] == "categorical":
        return symbols
    cap = int(info["cap"])
    escape = 2 * cap + 1
    output = symbols.astype(np.int64) - cap
    mask = symbols == escape
    tail_start = int(info["tail_offset"])
    tail_end = tail_start + int(info["tail_length"])
    output[mask] = _varint_decode(payload[tail_start:tail_end], int(info["n_escape"]))
    return output.reshape(info["shape"])


def _nearest_codebook(vectors, codebook, chunk=16384):
    indices = np.empty(len(vectors), dtype=np.int32)
    for start in range(0, len(vectors), chunk):
        block = vectors[start:start + chunk]
        distance = (
            np.sum(block * block, axis=1, keepdims=True)
            + np.sum(codebook * codebook, axis=1)[None, :]
            - 2.0 * block @ codebook.T
        )
        indices[start:start + len(block)] = np.argmin(distance, axis=1)
    return indices


def _fit_codebook(vectors, size, iterations, sample_size, seed):
    if len(vectors) == 0:
        return np.zeros((1, vectors.shape[1]), dtype=np.float16)
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(vectors), size=min(len(vectors), sample_size), replace=False)
    sample = vectors[sample_indices].astype(np.float32)
    size = min(size, len(sample))
    initial = np.linspace(0, len(sample) - 1, size).round().astype(np.int64)
    codebook = sample[initial].copy()
    for _ in range(iterations):
        assignment = _nearest_codebook(sample, codebook)
        sums = np.zeros_like(codebook)
        counts = np.bincount(assignment, minlength=size)
        np.add.at(sums, assignment, sample)
        nonempty = counts > 0
        codebook[nonempty] = sums[nonempty] / counts[nonempty, None]
        if bool((~nonempty).any()):
            replacement = rng.choice(len(sample), size=int((~nonempty).sum()), replace=False)
            codebook[~nonempty] = sample[replacement]
    return codebook.astype(np.float16)


def logits_to_cdfs(logits):
    """Build portable CDFs from fixed-point logits using integer arithmetic."""
    logits = np.asarray(logits, dtype=np.float32)
    quantized = np.clip(np.rint(logits * 16.0), -128, 127).astype(np.int16)
    if quantized.ndim != 2 or quantized.shape[1] < 1:
        raise ValueError("CRGS1 context logits must be [N, alphabet]")
    alphabet = quantized.shape[1]
    if alphabet > 256:
        raise ValueError("CRGS1 neural alphabet exceeds 256")
    # LUT[k] approximates exp(-k/16). The recurrence is deliberately integer
    # only, so encoder and decoder construct bit-identical CDFs across libm/CPU.
    lut = np.empty(256, dtype=np.int64)
    lut[0] = 1 << 24
    for index in range(1, len(lut)):
        lut[index] = max(1, (int(lut[index - 1]) * 61565 + 32768) // 65536)
    distance = quantized.max(axis=1, keepdims=True).astype(np.int32) - quantized
    weights = lut[distance]
    remaining = (1 << 16) - alphabet
    weighted = weights * remaining
    totals = weights.sum(axis=1, keepdims=True)
    frequencies = weighted // totals + 1
    remainders = weighted % totals
    deficit = (1 << 16) - frequencies.sum(axis=1)
    order = np.argsort(-remainders, axis=1, kind="stable")
    increments = np.arange(alphabet)[None, :] < deficit[:, None]
    rows = np.broadcast_to(np.arange(len(quantized))[:, None], order.shape)
    frequencies[rows[increments], order[increments]] += 1
    cdfs = np.empty((len(quantized), alphabet + 1), dtype=np.int32)
    cdfs[:, 0] = 0
    cdfs[:, 1:] = np.cumsum(frequencies, axis=1, dtype=np.int64).astype(np.int32)
    return cdfs


def _context_weights_from_state(state):
    context = state["context_state"]
    return tuple(
        np.asarray(context[name], dtype=np.float16).astype(np.float32)
        for name in ("0.weight", "0.bias", "2.weight", "2.bias")
    )


def _context_logits(prediction, kind, weights, stages, alphabet):
    w0, b0, w1, b1 = weights
    one_hot = np.zeros((len(prediction), 3), dtype=np.float32)
    one_hot[:, kind] = 1.0
    inputs = np.concatenate((prediction.astype(np.float32), one_hot), axis=1)
    hidden = np.maximum(inputs @ w0.T + b0, 0.0)
    return (hidden @ w1.T + b1).reshape(len(prediction), stages, alphabet)


def _member_causal_tables(kinds, parents, group_id, is_representative):
    previous = np.arange(len(kinds), dtype=np.int64)
    depth = np.zeros(len(kinds), dtype=np.int64)
    n_leaves = int(group_id.max()) + 1 if len(group_id) else 0
    for leaf in range(n_leaves):
        reps = np.flatnonzero(is_representative & (group_id == leaf))
        if len(reps) != 1:
            raise ValueError("CRGS1 causal SH residuals requires one representative per leaf")
        last = int(reps[0])
        members = np.flatnonzero((kinds == 2) & (group_id == leaf))
        for level, member in enumerate(members.tolist()):
            if int(parents[member]) != int(reps[0]):
                raise ValueError("CRGS1 causal SH residuals parent/leaf mismatch")
            previous[member] = last
            depth[member] = level
            last = member
    return previous, depth


def _causal_prediction(decoded, parents, previous, depth, indices):
    parent = decoded[parents[indices]]
    prev = decoded[previous[indices]]
    return np.where((depth[indices] == 0)[:, None], parent, 0.5 * (parent + prev))


def _rvq_codebooks(prefix, vectors, stages, config, fixed_codebooks=None):
    residual = vectors.astype(np.float32).copy()
    codebooks = []
    for stage in range(stages):
        if fixed_codebooks is None:
            codebook = _fit_codebook(
                residual, config.rvq_codebook_size, config.rvq_iterations,
                config.rvq_sample_size, seed=1701 + stage + 31 * len(prefix),
            )
        else:
            codebook = np.asarray(fixed_codebooks[stage], dtype=np.float16)
        codebooks.append(codebook)
        if len(residual):
            indices = _nearest_codebook(residual, codebook.astype(np.float32))
            residual = residual - codebook.astype(np.float32)[indices]
    return codebooks


def _assign_rvq(vectors, codebooks, stages, tolerance):
    residual = vectors.astype(np.float32).copy()
    all_indices = []
    errors = []
    reconstruction = np.zeros_like(residual)
    for stage in range(stages):
        codebook = np.asarray(codebooks[stage], dtype=np.float16)
        codebook_f32 = codebook.astype(np.float32)
        indices = _nearest_codebook(residual, codebook_f32)
        selected = codebook_f32[indices]
        reconstruction += selected
        residual = vectors - reconstruction
        all_indices.append(indices)
        errors.append(np.sqrt(np.mean(residual * residual, axis=1)))
    errors = np.stack(errors, axis=1) if errors else np.empty((len(vectors), 0))
    stage_count = np.full(len(vectors), stages, dtype=np.int32)
    for stage in range(stages):
        eligible = (stage_count == stages) & (errors[:, stage] <= tolerance)
        stage_count[eligible] = stage + 1
    reconstruction.fill(0)
    for stage, (codebook, indices) in enumerate(zip(codebooks, all_indices)):
        active = stage_count > stage
        reconstruction[active] += codebook.astype(np.float32)[indices[active]]
    return stage_count, all_indices, reconstruction


def _encode_member_rvq_causal(
    writer, prefix, latent, indices, decoded, parents, previous, depth,
    stages, tolerance, config, fixed_codebooks=None, context=None,
):
    if len(indices) == 0:
        return
    seed_prediction = _causal_prediction(latent, parents, previous, depth, indices)
    seed_residual = latent[indices] - seed_prediction
    codebooks = _rvq_codebooks(
        prefix, seed_residual, stages, config, fixed_codebooks=fixed_codebooks
    )
    for stage, codebook in enumerate(codebooks):
        writer.raw(prefix + "_codebook_{}".format(stage), codebook)
    local_of_canonical = np.full(len(latent), -1, dtype=np.int64)
    local_of_canonical[indices] = np.arange(len(indices), dtype=np.int64)
    max_depth = int(depth[indices].max()) if len(indices) else -1
    stage_count = np.zeros(len(indices), dtype=np.int32)
    all_indices = [np.zeros(len(indices), dtype=np.int32) for _ in range(stages)]
    predictions = np.zeros((len(indices), latent.shape[1]), dtype=np.float32)
    for level in range(max_depth + 1):
        batch = indices[depth[indices] == level]
        if len(batch) == 0:
            continue
        local = local_of_canonical[batch]
        prediction = _causal_prediction(decoded, parents, previous, depth, batch)
        target = latent[batch] - prediction
        batch_stage_count, batch_indices, reconstruction = _assign_rvq(
            target, codebooks, stages, tolerance
        )
        predictions[local] = prediction
        stage_count[local] = batch_stage_count
        for stage in range(stages):
            all_indices[stage][local] = batch_indices[stage]
        decoded[batch] = prediction + reconstruction
    writer.categorical(prefix + "_stage_count", stage_count, alphabet=stages + 1)
    for stage in range(stages):
        for level in range(max_depth + 1):
            local = np.flatnonzero(depth[indices] == level)
            active = local[stage_count[local] > stage]
            name = prefix + "_d{}_index_{}".format(level, stage)
            if context is None:
                writer.categorical(name, all_indices[stage][active], alphabet=len(codebooks[stage]))
            else:
                _, kind, weights = context
                writer.dynamic_context(
                    name, all_indices[stage][active], predictions[active],
                    kind, weights, stages, len(codebooks[stage]), stage,
                )


def _decode_member_rvq_causal(
    header, payload, prefix, indices, latent, parents, previous, depth,
    stages, dimension, context=None,
):
    if len(indices) == 0:
        return
    stage_count = _read_stream(prefix + "_stage_count", header, payload).astype(np.int32)
    if (
        len(stage_count) != len(indices)
        or bool((stage_count < 1).any())
        or bool((stage_count > stages).any())
    ):
        raise ValueError("invalid CRGS1 causal RVQ stage counts")
    codebooks = [
        _read_stream(prefix + "_codebook_{}".format(stage), header, payload).astype(np.float32)
        for stage in range(stages)
    ]
    local_of_canonical = np.full(len(latent), -1, dtype=np.int64)
    local_of_canonical[indices] = np.arange(len(indices), dtype=np.int64)
    max_depth = int(depth[indices].max()) if len(indices) else -1
    for level in range(max_depth + 1):
        batch = indices[depth[indices] == level]
        if len(batch) == 0:
            continue
        local = local_of_canonical[batch]
        prediction = _causal_prediction(latent, parents, previous, depth, batch)
        reconstruction = np.zeros((len(batch), dimension), dtype=np.float32)
        for stage in range(stages):
            active = stage_count[local] > stage
            dynamic_context = None
            if context is not None:
                _, kind, weights = context
                dynamic_context = (
                    prediction[active], kind, weights, stages,
                    len(codebooks[stage]), stage,
                )
            symbols = _read_stream(
                prefix + "_d{}_index_{}".format(level, stage),
                header, payload, dynamic_context=dynamic_context,
            ).astype(np.int64)
            if len(symbols) != int(active.sum()) or (
                len(symbols) and int(symbols.max()) >= len(codebooks[stage])
            ):
                raise ValueError("invalid CRGS1 causal RVQ indices")
            reconstruction[active] += codebooks[stage][symbols]
        latent[batch] = prediction + reconstruction


def _encode_rvq(
    writer, prefix, vectors, stages, tolerance, config,
    fixed_codebooks=None, context=None,
):
    residual = vectors.astype(np.float32).copy()
    codebooks = []
    all_indices = []
    errors = []
    reconstruction = np.zeros_like(residual)
    for stage in range(stages):
        if fixed_codebooks is None:
            codebook = _fit_codebook(
                residual, config.rvq_codebook_size, config.rvq_iterations,
                config.rvq_sample_size, seed=1701 + stage + 31 * len(prefix),
            )
        else:
            codebook = np.asarray(fixed_codebooks[stage], dtype=np.float16)
        codebook_f32 = codebook.astype(np.float32)
        indices = _nearest_codebook(residual, codebook_f32)
        selected = codebook_f32[indices]
        reconstruction += selected
        residual = vectors - reconstruction
        codebooks.append(codebook)
        all_indices.append(indices)
        errors.append(np.sqrt(np.mean(residual * residual, axis=1)))
    errors = np.stack(errors, axis=1) if errors else np.empty((len(vectors), 0))
    stage_count = np.full(len(vectors), stages, dtype=np.int32)
    for stage in range(stages):
        eligible = (stage_count == stages) & (errors[:, stage] <= tolerance)
        stage_count[eligible] = stage + 1
    writer.categorical(prefix + "_stage_count", stage_count, alphabet=stages + 1)
    for stage, (codebook, indices) in enumerate(zip(codebooks, all_indices)):
        writer.raw(prefix + "_codebook_{}".format(stage), codebook)
        active = stage_count > stage
        if context is None:
            writer.categorical(
                prefix + "_index_{}".format(stage), indices[active], alphabet=len(codebook)
            )
        else:
            prediction, kind, weights = context
            writer.dynamic_context(
                prefix + "_index_{}".format(stage), indices[active],
                prediction[active], kind, weights, stages, len(codebook), stage,
            )
    reconstruction.fill(0)
    for stage, (codebook, indices) in enumerate(zip(codebooks, all_indices)):
        active = stage_count > stage
        reconstruction[active] += codebook.astype(np.float32)[indices[active]]
    return reconstruction


def _decode_rvq(
    header, payload, prefix, count, stages, dimension, context=None
):
    stage_count = _read_stream(prefix + "_stage_count", header, payload).astype(np.int32)
    if len(stage_count) != count or bool((stage_count < 1).any()) or bool((stage_count > stages).any()):
        raise ValueError("invalid CRGS1 RVQ stage counts")
    reconstruction = np.zeros((count, dimension), dtype=np.float32)
    for stage in range(stages):
        codebook = _read_stream(prefix + "_codebook_{}".format(stage), header, payload).astype(np.float32)
        active = stage_count > stage
        dynamic_context = None
        if context is not None:
            prediction, kind, weights = context
            dynamic_context = (
                prediction[active], kind, weights, stages, len(codebook), stage
            )
        indices = _read_stream(
            prefix + "_index_{}".format(stage), header, payload,
            dynamic_context=dynamic_context,
        ).astype(np.int64)
        if len(indices) != int(active.sum()) or (len(indices) and int(indices.max()) >= len(codebook)):
            raise ValueError("invalid CRGS1 RVQ indices")
        reconstruction[active] += codebook[indices]
    return reconstruction


def _quantize(values, step):
    result = np.rint(np.asarray(values, dtype=np.float64) / float(step))
    if result.size and max(abs(float(result.min())), abs(float(result.max()))) >= 2.0 ** 62:
        raise OverflowError("CRGS1 quantized integer exceeds int64")
    return result.astype(np.int64)


def _component_bytes(info):
    # The bundled static-int blob already contains CDF, rANS bytes, and varint
    # tails. Native CRGS1 integer streams keep tails outside length.
    length = int(info["length"])
    if info.get("kind") != "static_int":
        length += int(info.get("tail_length", 0))
    return length


def encode_scene(
    ply_path, bitstream_path, config=None, side_information=None, compression_state=None
):
    config = config or SceneCodecConfig()
    config.validate()
    if compression_state is None:
        raise ValueError("CRGS1 encoding requires compression_state.pt")
    if (
        compression_state.get("format") != "causal_sh_residuals"
        or compression_state.get("version") != 1
    ):
        raise ValueError("unsupported causal SH residual state")
    settings = dict(config.values)
    model = _read_model(ply_path)
    if len(model["xyz"]) == 0:
        raise ValueError("cannot compress an empty Gaussian model")
    source_gaussians = len(model["xyz"])
    geometry_state = (
        normalize_geometry_state(
            compression_state["geometry_state"], source_gaussians
        )
        if compression_state is not None and compression_state.get("geometry_state") is not None
        else None
    )
    if geometry_state is None:
        raise ValueError("CRGS1 requires a causal geometry residual state")
    opacity_probability = 1.0 / (
        1.0 + np.exp(-np.clip(model["opacity"][:, 0], -80.0, 80.0))
    )
    keep = opacity_probability >= float(settings["opacity_prune"])
    learned_pruning = False
    if compression_state is not None and "keep_logits" in compression_state:
        logits = np.asarray(compression_state["keep_logits"], dtype=np.float64).reshape(-1)
        if len(logits) != len(keep):
            raise ValueError("causal compression QAT keep-gate size mismatch")
        learned_keep = logits >= 0.0
        state_kinds = np.asarray(compression_state["kinds"], dtype=np.int64).reshape(-1)
        if len(state_kinds) != len(keep):
            raise ValueError("causal compression QAT kind table size mismatch")
        learned_keep[state_kinds <= 1] = True
        # V3 geometry uses a frozen one-to-one canonical order.  The first
        # strict-quality model therefore keeps every Gaussian; pruning needs a
        # separately trained topology-aware codec version.
        if geometry_state is not None:
            learned_keep[:] = True
        if not bool(learned_keep.any()):
            learned_keep[int(np.argmax(logits))] = True
        # A QAT export uses the learned gate as the single pruning decision;
        # the opacity threshold is only an offline-codec fallback.
        keep = learned_keep
        learned_pruning = True
    elif compression_state is not None:
        keep[:] = True
    if not bool(keep.all()):
        selected = np.flatnonzero(keep)
        for name in ("xyz", "dc", "rest", "opacity", "scale", "rotation"):
            model[name] = model[name][keep]
    if geometry_state is not None:
        if not bool(keep.all()):
            raise ValueError("causal geometry geometry does not permit implicit pruning")
        hierarchy = geometry_hierarchy(geometry_state, len(model["xyz"]))
    elif compression_state is None:
        hierarchy = build_explicit_hierarchy(model, config)
    elif bool(keep.all()):
        hierarchy = hierarchy_from_qat_state(compression_state, len(model["xyz"]))
    else:
        original_parents = np.asarray(compression_state["parents"], dtype=np.int64)
        original_kinds = np.asarray(compression_state["kinds"], dtype=np.int64)
        inverse = np.full(len(keep), -1, dtype=np.int64)
        inverse[selected] = np.arange(len(selected))
        selected_parents = original_parents[selected].copy()
        child = selected_parents >= 0
        selected_parents[child] = inverse[selected_parents[child]]
        if bool((selected_parents[child] < 0).any()):
            raise ValueError("causal compression keep gate removed a required parent")
        reduced_state = {
            "parents": selected_parents,
            "kinds": original_kinds[selected],
        }
        hierarchy = hierarchy_from_qat_state(reduced_state, len(selected))
    order = hierarchy["order"]
    xyz = model["xyz"][order]
    scale = model["scale"][order]
    rotation = _quat_normalize(model["rotation"][order])
    dc = model["dc"][order]
    opacity = model["opacity"][order]
    parents = hierarchy["parents"]
    kinds = hierarchy["kinds"]
    previous_member, member_depth = _member_causal_tables(
        kinds, parents, hierarchy["group_id"], hierarchy["is_representative"]
    )
    roots = kinds == 0
    representatives = kinds == 1
    members = kinds == 2
    bbox_min, bbox_max = xyz.min(0), xyz.max(0)
    extent = max(float((bbox_max - bbox_min).max()), 1e-8)
    xyz_absolute_step = extent / float((1 << settings["xyz_bits"]) - 1)
    local_scale_floor = extent / float(1 << 16)

    child_indices = np.flatnonzero(~roots)
    parent_indices = parents[child_indices]
    parent_rotation = rotation[parent_indices]
    local_xyz = (xyz[child_indices] - xyz[parent_indices])[:, None, :] @ _quat_to_matrix(parent_rotation)
    local_xyz = local_xyz[:, 0, :] / np.maximum(
        np.exp(scale[parent_indices]), local_scale_floor
    )
    scale_residual = scale[child_indices] - scale[parent_indices]
    rotation_residual = _quat_log(_quat_multiply(
        _quat_conjugate(parent_rotation), rotation[child_indices]
    ))

    writer = _StreamWriter()
    writer.raw("leaf_lengths", hierarchy["leaf_lengths"])
    writer.raw("super_lengths", hierarchy["super_lengths"])
    if geometry_state is not None:
        absolute_xyz, absolute_scale = quantize_geometry(
            model["xyz"], model["scale"], geometry_state
        )
        absolute_xyz = absolute_xyz[order]
        absolute_scale = absolute_scale[order]
        lengths_i64 = np.asarray(hierarchy["leaf_lengths"], dtype=np.int64)
        rep_starts = np.cumsum(np.concatenate(([0], lengths_i64[:-1])))
        member_mask = np.ones(len(order), dtype=bool)
        member_mask[rep_starts] = False
        rep_xyz_q = absolute_xyz[rep_starts]
        rep_scale_q = absolute_scale[rep_starts]
        member_xyz_q = []
        member_scale_q = []
        for start, length in zip(rep_starts.tolist(), lengths_i64.tolist()):
            stop = start + int(length)
            member_xyz_q.append(absolute_xyz[start + 1:stop] - absolute_xyz[start])
            member_scale_q.append(absolute_scale[start + 1:stop] - absolute_scale[start])
        member_xyz_q = (
            np.concatenate(member_xyz_q).astype(np.int32)
            if member_xyz_q else np.empty((0, 3), dtype=np.int32)
        )
        member_scale_q = (
            np.concatenate(member_scale_q).astype(np.int32)
            if member_scale_q else np.empty((0, 3), dtype=np.int32)
        )
        cap_limit = int(geometry_state.get("static_cap_limit", 4095))
        for axis in range(3):
            writer.static_integers(
                "geometry_representative_xyz_{}".format(axis), rep_xyz_q[:, axis], cap_limit
            )
            writer.causal_static_integers(
                "geometry_member_xyz_{}".format(axis), member_xyz_q[:, axis],
                _causal_difference(member_xyz_q[:, axis], lengths_i64), cap_limit,
            )
            writer.static_integers(
                "geometry_representative_scale_{}".format(axis), rep_scale_q[:, axis], cap_limit
            )
            writer.causal_static_integers(
                "geometry_member_scale_{}".format(axis), member_scale_q[:, axis],
                _causal_difference(member_scale_q[:, axis], lengths_i64), cap_limit,
            )
    else:
        writer.integers("root_xyz", _quantize(xyz[roots] - bbox_min, xyz_absolute_step), config.scalar_cap)
        writer.integers("child_xyz", _quantize(local_xyz, settings["xyz_residual_step"]), config.scalar_cap)
        writer.integers("root_scale", _quantize(scale[roots], settings["scale_step"]), config.scalar_cap)
        writer.integers("child_scale", _quantize(scale_residual, settings["scale_step"]), config.scalar_cap)
    writer.integers("root_rotation", _quantize(rotation[roots], settings["rotation_step"]), config.scalar_cap)
    writer.integers("child_rotation", _quantize(rotation_residual, settings["rotation_step"]), config.scalar_cap)
    writer.integers("dc", _quantize(dc, settings["dc_step"]), config.scalar_cap)
    writer.integers("opacity", _quantize(opacity, settings["opacity_step"]), config.scalar_cap)

    rest = model["rest"][order].reshape(len(order), 3, 15)
    rank = int(settings["sh_rank"])
    mean = np.asarray(compression_state["mean"], dtype=np.float16).astype(np.float32)
    basis = np.asarray(compression_state["basis"], dtype=np.float16)
    if basis.shape != (15, rank) or mean.shape != (3, 15):
        raise ValueError("causal SH transform has an invalid shape")
    centered = rest - mean[None, :, :]
    basis_f32 = basis.astype(np.float32)
    latent = np.einsum("nch,hr->ncr", centered, basis_f32).reshape(len(order), 3 * rank)
    writer.raw("sh_mean", mean.astype(np.float16))
    writer.raw("sh_basis", basis)
    context_weights = None
    if compression_state is not None and "context_state" in compression_state:
        context_weights = _context_weights_from_state(compression_state)
        for name, value in zip(
            ("context_w0", "context_b0", "context_w1", "context_b1"),
            context_weights,
        ):
            writer.raw(name, value.astype(np.float16))

    decoded_latent = np.zeros_like(latent, dtype=np.float32)
    for kind_value, prefix, mask in (
        (0, "sh_root", roots), (1, "sh_rep", representatives), (2, "sh_member", members)
    ):
        indices = np.flatnonzero(mask)
        fixed_codebooks = None
        if compression_state is not None:
            fixed_codebooks = np.asarray(compression_state["codebooks"])[kind_value]
            if (
                fixed_codebooks.ndim != 3
                or fixed_codebooks.shape[0] != int(settings["rvq_stages"])
                or fixed_codebooks.shape[2] != latent.shape[1]
                or fixed_codebooks.shape[1] < 2
                or fixed_codebooks.shape[1] > 256
            ):
                raise ValueError("causal compression QAT codebooks do not match codec preset")
        if kind_value == 2:
            context = None
            if context_weights is not None:
                context = (None, kind_value, context_weights)
            _encode_member_rvq_causal(
                writer, prefix, latent, indices, decoded_latent,
                parents, previous_member, member_depth,
                int(settings["rvq_stages"]), float(settings["rvq_tolerance"]),
                config, fixed_codebooks=fixed_codebooks, context=context,
            )
        else:
            prediction = np.zeros((len(indices), latent.shape[1]), dtype=np.float32)
            if kind_value:
                prediction = decoded_latent[parents[indices]]
            residual = latent[indices] - prediction
            context = None
            if context_weights is not None:
                context = (prediction, kind_value, context_weights)
            decoded_residual = _encode_rvq(
                writer, prefix, residual, int(settings["rvq_stages"]),
                float(settings["rvq_tolerance"]), config,
                fixed_codebooks=fixed_codebooks,
                context=context,
            )
            decoded_latent[indices] = prediction + decoded_residual

    payload = writer.finish()
    header = {
        "format": "CompressedRadianceGaussianScene",
        "version": 1,
        "entropy_backend": (
            "rans16-causal-neural-context"
            if context_weights is not None else "rans16-causal-static-context"
        ),
        "geometry_model": "causal_geometry_residuals",
        "appearance_model": "causal_sh_residuals",
        "n_gaussians": int(len(order)),
        "source_gaussians": int(source_gaussians),
        "n_pruned": int((~keep).sum()),
        "learned_pruning": learned_pruning,
        "n_leaf_groups": int(len(hierarchy["leaf_lengths"])),
        "n_super_groups": int(len(hierarchy["super_lengths"])),
        "rest_count": 45,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "local_scale_floor": local_scale_floor,
        "settings": settings,
        "streams": writer.metadata,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "training_state_used": True,
        "neural_context": bool(context_weights is not None),
    }
    if geometry_state is not None:
        header["causal_geometry"] = {
            "version": int(geometry_state.get("version", 1)),
            "bbox_min": geometry_state["bbox_min"].tolist(),
            "bbox_max": geometry_state["bbox_max"].tolist(),
            "xyz_step": float(geometry_state["xyz_step"]),
            "xyz_step_ratio": float(geometry_state["xyz_step_ratio"]),
            "scale_step": float(geometry_state["scale_step"]),
            "member_order": geometry_state["member_order"],
            "leaf_policy": geometry_state["leaf_policy"],
            "leaf_max_size": int(geometry_state["leaf_max_size"]),
            "static_cap_limit": int(geometry_state["static_cap_limit"]),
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
    result = dict(header)
    result["bitstream_bytes"] = os.path.getsize(bitstream_path)
    result["source_ply_bytes"] = os.path.getsize(ply_path)
    result["compression_ratio"] = result["bitstream_bytes"] / max(result["source_ply_bytes"], 1)
    result["bits_per_gaussian"] = (
        8.0 * result["bitstream_bytes"] / max(result["n_gaussians"], 1)
    )
    result["bits_per_source_gaussian"] = (
        8.0 * result["bitstream_bytes"] / max(result["source_gaussians"], 1)
    )
    result["component_bytes"] = {
        name: _component_bytes(info)
        for name, info in writer.metadata.items()
    }
    result["component_bytes"]["__container_header__"] = (
        len(MAGIC) + 4 + len(header_bytes)
    )
    return result


def _read_container(bitstream_path):
    with open(bitstream_path, "rb") as handle:
        if handle.read(len(MAGIC)) != MAGIC:
            raise ValueError("not a CRGS1 bitstream")
        length_raw = handle.read(4)
        if len(length_raw) != 4:
            raise ValueError("truncated CRGS1 header")
        length = struct.unpack("<I", length_raw)[0]
        header_raw = handle.read(length)
        if len(header_raw) != length:
            raise ValueError("truncated CRGS1 header")
        header = json.loads(header_raw.decode("utf-8"))
        payload = handle.read()
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise ValueError("CRGS1 payload checksum mismatch")
    if (
        header.get("format") != "CompressedRadianceGaussianScene"
        or header.get("version") != 1
        or header.get("geometry_model") != "causal_geometry_residuals"
        or header.get("appearance_model") != "causal_sh_residuals"
    ):
        raise ValueError("unsupported CRGS1 scene format")
    return header, payload


def decode_scene(bitstream_path, ply_path):
    header, payload = _read_container(bitstream_path)
    n = int(header["n_gaussians"])
    settings = header["settings"]
    leaf_lengths = _read_stream("leaf_lengths", header, payload).astype(np.int64)
    super_lengths = _read_stream("super_lengths", header, payload).astype(np.int64)
    if int(leaf_lengths.sum()) != n or int(super_lengths.sum()) != len(leaf_lengths):
        raise ValueError("CRGS1 hierarchy lengths are inconsistent")
    n_reps = len(leaf_lengths)
    geometry_backend = header["geometry_model"]
    if geometry_backend == "causal_geometry_residuals":
        hierarchy = geometry_hierarchy({
            "format": "causal_geometry_residuals", "version": 1,
            "order": np.arange(n, dtype=np.int64),
            "lengths": leaf_lengths.astype(np.int32),
            "bbox_min": header["causal_geometry"]["bbox_min"],
            "bbox_max": header["causal_geometry"]["bbox_max"],
            "xyz_step": header["causal_geometry"]["xyz_step"],
            "scale_step": header["causal_geometry"]["scale_step"],
        }, n)
        parents = hierarchy["parents"]
        kinds = hierarchy["kinds"]
        group_id = hierarchy["group_id"]
        is_rep = hierarchy["is_representative"]
        n_roots = n_reps
    else:
        n_roots = len(super_lengths)
        kinds = np.concatenate((
            np.zeros(n_roots, dtype=np.uint8),
            np.ones(n_reps - n_roots, dtype=np.uint8),
            np.full(n - n_reps, 2, dtype=np.uint8),
        ))
        root_flags_leaf = np.zeros(n_reps, dtype=bool)
        root_leaf = np.zeros(n_reps, dtype=np.int64)
        start = 0
        for amount in super_lengths:
            root_flags_leaf[start] = True
            root_leaf[start:start + amount] = start
            start += amount
        rep_canonical = np.empty(n_reps, dtype=np.int64)
        rep_canonical[root_flags_leaf] = np.arange(n_roots)
        rep_canonical[~root_flags_leaf] = np.arange(n_roots, n_reps)
        parents = np.full(n, -1, dtype=np.int64)
        parents[rep_canonical[~root_flags_leaf]] = rep_canonical[root_leaf[~root_flags_leaf]]
        group_id = np.empty(n, dtype=np.int64)
        group_id[rep_canonical] = np.arange(n_reps)
        is_rep = np.zeros(n, dtype=bool)
        is_rep[rep_canonical] = True
        member_cursor = n_reps
        for leaf, length in enumerate(leaf_lengths):
            amount = int(length) - 1
            parents[member_cursor:member_cursor + amount] = rep_canonical[leaf]
            group_id[member_cursor:member_cursor + amount] = leaf
            member_cursor += amount
    previous_member, member_depth = _member_causal_tables(
        kinds, parents, group_id, is_rep
    )

    roots = kinds == 0
    children = ~roots
    bbox_min = np.asarray(header["bbox_min"], dtype=np.float64)
    extent = max(float((np.asarray(header["bbox_max"]) - bbox_min).max()), 1e-8)
    xyz_absolute_step = extent / float((1 << int(settings["xyz_bits"])) - 1)
    xyz = np.empty((n, 3), dtype=np.float64)
    scale = np.empty((n, 3), dtype=np.float64)
    rotation = np.empty((n, 4), dtype=np.float64)
    if geometry_backend == "causal_geometry_residuals":
        causal_info = header["causal_geometry"]
        causal_bbox = np.asarray(causal_info["bbox_min"], dtype=np.float64)
        causal_xyz_step = float(causal_info["xyz_step"])
        causal_scale_step = float(causal_info["scale_step"])
        rep_starts = np.cumsum(np.concatenate((
            np.asarray([0], dtype=np.int64), leaf_lengths[:-1]
        )))
        member_mask = np.ones(n, dtype=bool)
        member_mask[rep_starts] = False
        rep_xyz_q = np.column_stack([
            _read_stream("geometry_representative_xyz_{}".format(axis), header, payload)
            for axis in range(3)
        ]).astype(np.int64)
        rep_scale_q = np.column_stack([
            _read_stream("geometry_representative_scale_{}".format(axis), header, payload)
            for axis in range(3)
        ]).astype(np.int64)
        member_xyz = []
        member_scale = []
        for family, output in (("xyz", member_xyz), ("scale", member_scale)):
            for axis in range(3):
                name = "geometry_member_{}_{}".format(family, axis)
                values = _read_stream(name, header, payload).astype(np.int32)
                if header["streams"][name].get("predictor") == "previous_member":
                    values = _causal_restore(values, leaf_lengths)
                output.append(values.astype(np.int64))
        member_xyz_q = np.column_stack(member_xyz)
        member_scale_q = np.column_stack(member_scale)
        absolute_xyz = np.empty((n, 3), dtype=np.int64)
        absolute_scale = np.empty((n, 3), dtype=np.int64)
        absolute_xyz[rep_starts] = rep_xyz_q
        absolute_scale[rep_starts] = rep_scale_q
        cursor = 0
        for group, (start, length) in enumerate(zip(
            rep_starts.tolist(), leaf_lengths.tolist()
        )):
            amount = int(length) - 1
            absolute_xyz[start + 1:start + int(length)] = (
                member_xyz_q[cursor:cursor + amount] + rep_xyz_q[group]
            )
            absolute_scale[start + 1:start + int(length)] = (
                member_scale_q[cursor:cursor + amount] + rep_scale_q[group]
            )
            cursor += amount
        xyz[:] = absolute_xyz.astype(np.float64) * causal_xyz_step + causal_bbox
        scale[:] = absolute_scale.astype(np.float64) * causal_scale_step
    else:
        xyz[roots] = _read_stream("root_xyz", header, payload) * xyz_absolute_step + bbox_min
        scale[roots] = _read_stream("root_scale", header, payload) * float(settings["scale_step"])
    rotation[roots] = _quat_normalize(
        _read_stream("root_rotation", header, payload) * float(settings["rotation_step"])
    )
    child_xyz = (
        None if geometry_backend == "causal_geometry_residuals"
        else _read_stream("child_xyz", header, payload) * float(settings["xyz_residual_step"])
    )
    child_scale = (
        None if geometry_backend == "causal_geometry_residuals"
        else _read_stream("child_scale", header, payload) * float(settings["scale_step"])
    )
    child_rotation = _read_stream("child_rotation", header, payload) * float(settings["rotation_step"])
    local_scale_floor = float(header["local_scale_floor"])
    child_cursor = 0
    # Representatives precede members, so every parent is already decoded.
    for index in np.flatnonzero(children):
        parent = parents[index]
        if geometry_backend != "causal_geometry_residuals":
            local = child_xyz[child_cursor] * np.maximum(np.exp(scale[parent]), local_scale_floor)
            xyz[index] = local @ _quat_to_matrix(rotation[parent]).T + xyz[parent]
            scale[index] = scale[parent] + child_scale[child_cursor]
        rotation[index] = _quat_normalize(_quat_multiply(
            rotation[parent][None, :], _quat_exp(child_rotation[child_cursor][None, :])
        ))[0]
        child_cursor += 1
    dc = _read_stream("dc", header, payload) * float(settings["dc_step"])
    opacity = _read_stream("opacity", header, payload) * float(settings["opacity_step"])

    rank = int(settings["sh_rank"])
    stages = int(settings["rvq_stages"])
    dimension = 3 * rank
    latent = np.zeros((n, dimension), dtype=np.float32)
    context_weights = None
    if header.get("neural_context", False):
        context_weights = tuple(
            _read_stream(name, header, payload).astype(np.float32)
            for name in ("context_w0", "context_b0", "context_w1", "context_b1")
        )
    for kind_value, prefix in ((0, "sh_root"), (1, "sh_rep"), (2, "sh_member")):
        indices = np.flatnonzero(kinds == kind_value)
        context = None
        if context_weights is not None:
            context = (None, kind_value, context_weights)
        if kind_value == 2:
            _decode_member_rvq_causal(
                header, payload, prefix, indices, latent, parents,
                previous_member, member_depth, stages, dimension,
                context=context,
            )
        else:
            prediction = np.zeros((len(indices), dimension), dtype=np.float32)
            if kind_value:
                prediction = latent[parents[indices]]
            context = None
            if context_weights is not None:
                context = (prediction, kind_value, context_weights)
            residual = _decode_rvq(
                header, payload, prefix, len(indices), stages, dimension,
                context=context,
            )
            if kind_value:
                latent[indices] = prediction + residual
            else:
                latent[indices] = residual
    mean = _read_stream("sh_mean", header, payload).astype(np.float32)
    basis = _read_stream("sh_basis", header, payload).astype(np.float32)
    rest = np.einsum("ncr,hr->nch", latent.reshape(n, 3, rank), basis) + mean[None, :, :]
    rest = rest.reshape(n, 45)
    _write_ply(
        ply_path, xyz, dc, rest, opacity, scale, rotation,
        group_id, np.ones(n, dtype=bool), group_id, is_rep, True,
    )
    return header


def inspect_scene(bitstream_path):
    header, payload = _read_container(bitstream_path)
    components = {
        name: _component_bytes(info)
        for name, info in header["streams"].items()
    }
    components["__container_header__"] = os.path.getsize(bitstream_path) - len(payload)
    return {
        "format": header["format"],
        "version": header["version"],
        "geometry_model": header["geometry_model"],
        "appearance_model": header["appearance_model"],
        "n_gaussians": header["n_gaussians"],
        "n_leaf_groups": header["n_leaf_groups"],
        "n_super_groups": header["n_super_groups"],
        "payload_bytes": len(payload),
        "bitstream_bytes": os.path.getsize(bitstream_path),
        "bits_per_gaussian": 8.0 * os.path.getsize(bitstream_path) / max(int(header["n_gaussians"]), 1),
        "bits_per_source_gaussian": (
            8.0 * os.path.getsize(bitstream_path)
            / max(int(header.get("source_gaussians", header["n_gaussians"])), 1)
        ),
        "component_bytes": dict(sorted(components.items(), key=lambda item: -item[1])),
    }
