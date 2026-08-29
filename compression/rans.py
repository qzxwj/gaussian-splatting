"""Deterministic 16-bit static-CDF rANS with an optional C++ backend."""

import bisect
import struct

import numpy as np


SCALE_BITS = 16
SCALE = 1 << SCALE_BITS
RANS_L = 1 << 23

try:
    import rrans_ext as _extension
except ImportError:
    _extension = None


def pmf_to_cdf(counts):
    """Normalize non-negative counts to a strictly increasing 16-bit CDF."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if counts.size == 0 or not np.isfinite(counts).all() or bool((counts < 0).any()):
        raise ValueError("invalid PMF counts")
    weights = counts + 1.0
    if weights.size > SCALE:
        raise ValueError("rANS alphabet exceeds 16-bit precision")
    remaining = SCALE - weights.size
    scaled = weights / weights.sum() * remaining
    frequencies = np.floor(scaled).astype(np.int64) + 1
    deficit = SCALE - int(frequencies.sum())
    fractions = scaled - np.floor(scaled)
    if deficit > 0:
        order = np.lexsort((np.arange(weights.size), -fractions))
        frequencies[order[:deficit]] += 1
    elif deficit < 0:
        removable = np.flatnonzero(frequencies > 1)
        order = removable[np.lexsort((removable, fractions[removable]))]
        for index in order:
            amount = min(int(frequencies[index] - 1), -deficit)
            frequencies[index] -= amount
            deficit += amount
            if deficit == 0:
                break
    if int(frequencies.sum()) != SCALE or bool((frequencies <= 0).any()):
        raise RuntimeError("failed to construct normalized CDF")
    return np.concatenate(([0], np.cumsum(frequencies))).astype(np.int32)


def _validate(symbols, cdf):
    symbols = np.asarray(symbols, dtype=np.int32).reshape(-1)
    cdf = np.asarray(cdf, dtype=np.int32).reshape(-1)
    if cdf.size < 2 or int(cdf[0]) != 0 or int(cdf[-1]) != SCALE:
        raise ValueError("CDF endpoints must be 0 and 65536")
    if bool((np.diff(cdf.astype(np.int64)) <= 0).any()):
        raise ValueError("CDF must be strictly increasing")
    if symbols.size and (int(symbols.min()) < 0 or int(symbols.max()) >= cdf.size - 1):
        raise ValueError("symbol outside CDF alphabet")
    return symbols, cdf


def encode_static(symbols, cdf, force_python=False):
    symbols, cdf = _validate(symbols, cdf)
    if _extension is not None and not force_python:
        import torch
        result = _extension.encode_static(torch.from_numpy(symbols), torch.from_numpy(cdf))
        return result.numpy().tobytes()
    state = RANS_L
    renorm = bytearray()
    for symbol in symbols[::-1].tolist():
        start = int(cdf[symbol])
        frequency = int(cdf[symbol + 1]) - start
        x_max = ((RANS_L >> SCALE_BITS) << 8) * frequency
        while state >= x_max:
            renorm.append(state & 0xff)
            state >>= 8
        state = ((state // frequency) << SCALE_BITS) + (state % frequency) + start
    return struct.pack("<I", state) + bytes(reversed(renorm))


def decode_static(payload, cdf, n_symbols, force_python=False):
    _, cdf = _validate(np.empty(0, dtype=np.int32), cdf)
    if n_symbols < 0:
        raise ValueError("negative symbol count")
    payload = bytes(payload)
    if _extension is not None and not force_python:
        import torch
        byte_array = np.frombuffer(payload, dtype=np.uint8).copy()
        return _extension.decode_static(
            torch.from_numpy(byte_array), torch.from_numpy(cdf), int(n_symbols)
        ).numpy()
    if len(payload) < 4:
        raise ValueError("truncated rANS state")
    state = struct.unpack("<I", payload[:4])[0]
    offset = 4
    output = np.empty(n_symbols, dtype=np.int32)
    cdf_list = cdf.tolist()
    for index in range(n_symbols):
        cumulative = state & (SCALE - 1)
        symbol = bisect.bisect_right(cdf_list, cumulative) - 1
        if symbol < 0 or symbol >= len(cdf) - 1:
            raise ValueError("invalid rANS cumulative frequency")
        output[index] = symbol
        start = int(cdf[symbol])
        frequency = int(cdf[symbol + 1]) - start
        state = frequency * (state >> SCALE_BITS) + cumulative - start
        while state < RANS_L:
            if offset >= len(payload):
                raise ValueError("truncated rANS renormalization bytes")
            state = (state << 8) | payload[offset]
            offset += 1
    if offset != len(payload):
        raise ValueError("trailing bytes in rANS payload")
    return output


def _validate_dynamic(symbols, cdfs):
    symbols = np.asarray(symbols, dtype=np.int32).reshape(-1)
    cdfs = np.asarray(cdfs, dtype=np.int32)
    if cdfs.ndim != 2 or len(cdfs) != len(symbols) or cdfs.shape[1] < 2:
        raise ValueError("dynamic CDF shape mismatch")
    if bool((cdfs[:, 0] != 0).any()) or bool((cdfs[:, -1] != SCALE).any()):
        raise ValueError("invalid dynamic CDF endpoints")
    if bool((np.diff(cdfs.astype(np.int64), axis=1) <= 0).any()):
        raise ValueError("dynamic CDF rows must be strictly increasing")
    if len(symbols) and (bool((symbols < 0).any()) or bool((symbols >= cdfs.shape[1] - 1).any())):
        raise ValueError("dynamic symbol outside alphabet")
    return symbols, np.ascontiguousarray(cdfs)


def encode_dynamic(symbols, cdfs, force_python=False):
    symbols, cdfs = _validate_dynamic(symbols, cdfs)
    if _extension is not None and not force_python:
        import torch
        return _extension.encode_dynamic(
            torch.from_numpy(symbols), torch.from_numpy(cdfs)
        ).numpy().tobytes()
    state = RANS_L
    renorm = bytearray()
    for index in range(len(symbols) - 1, -1, -1):
        symbol = int(symbols[index]); row = cdfs[index]
        start = int(row[symbol]); frequency = int(row[symbol + 1]) - start
        x_max = ((RANS_L >> SCALE_BITS) << 8) * frequency
        while state >= x_max:
            renorm.append(state & 0xff); state >>= 8
        state = ((state // frequency) << SCALE_BITS) + state % frequency + start
    return struct.pack("<I", state) + bytes(reversed(renorm))


def decode_dynamic(payload, cdfs, force_python=False):
    cdfs = np.asarray(cdfs, dtype=np.int32)
    dummy = np.zeros(len(cdfs), dtype=np.int32)
    _, cdfs = _validate_dynamic(dummy, cdfs)
    payload = bytes(payload)
    if _extension is not None and not force_python:
        import torch
        data = np.frombuffer(payload, dtype=np.uint8).copy()
        return _extension.decode_dynamic(torch.from_numpy(data), torch.from_numpy(cdfs)).numpy()
    if len(payload) < 4:
        raise ValueError("truncated dynamic rANS state")
    state = struct.unpack("<I", payload[:4])[0]; offset = 4
    output = np.empty(len(cdfs), dtype=np.int32)
    for index, row in enumerate(cdfs):
        cumulative = state & (SCALE - 1)
        symbol = int(np.searchsorted(row, cumulative, side="right") - 1)
        output[index] = symbol
        start = int(row[symbol]); frequency = int(row[symbol + 1]) - start
        state = frequency * (state >> SCALE_BITS) + cumulative - start
        while state < RANS_L:
            if offset >= len(payload): raise ValueError("truncated dynamic rANS payload")
            state = (state << 8) | payload[offset]; offset += 1
    if offset != len(payload): raise ValueError("trailing dynamic rANS bytes")
    return output
