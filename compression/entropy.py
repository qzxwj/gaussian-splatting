"""Entropy-coded integer stream helpers for compressed Gaussian scenes."""

import math
import zlib

import numpy as np

from compression.rans import decode_static, encode_static, pmf_to_cdf


def causal_difference(values, lengths):
    array = np.asarray(values, dtype=np.int32)
    flat = array.reshape(-1).astype(np.int64)
    result = flat.copy()
    offset = 0
    for length in np.asarray(lengths, dtype=np.int64).reshape(-1):
        count = int(length) - 1
        if count < 0 or offset + count > len(flat):
            raise ValueError("invalid leaf lengths for causal transform")
        if count > 1:
            result[offset + 1:offset + count] = flat[offset + 1:offset + count] - flat[offset:offset + count - 1]
        offset += count
    if offset != len(flat):
        raise ValueError("member stream length does not match leaf lengths")
    if result.size and (result.min() < np.iinfo(np.int32).min or result.max() > np.iinfo(np.int32).max):
        raise OverflowError("causal difference exceeds int32")
    return result.astype(np.int32).reshape(array.shape)


def causal_restore(values, lengths):
    array = np.asarray(values, dtype=np.int32)
    flat = array.reshape(-1).astype(np.int64)
    result = flat.copy()
    offset = 0
    for length in np.asarray(lengths, dtype=np.int64).reshape(-1):
        count = int(length) - 1
        if count < 0 or offset + count > len(flat):
            raise ValueError("invalid leaf lengths for causal inverse")
        if count:
            result[offset:offset + count] = np.cumsum(flat[offset:offset + count], dtype=np.int64)
        offset += count
    if offset != len(flat):
        raise ValueError("member stream length does not match leaf lengths")
    if result.size and (result.min() < np.iinfo(np.int32).min or result.max() > np.iinfo(np.int32).max):
        raise OverflowError("restored causal residual exceeds int32")
    return result.astype(np.int32).reshape(array.shape)


def _zigzag_encode(value):
    return -2 * value - 1 if value < 0 else 2 * value


def _zigzag_decode(value):
    return -(value // 2) - 1 if value & 1 else value // 2


def _varint_encode(values):
    output = bytearray()
    for raw in values:
        value = _zigzag_encode(int(raw))
        while value >= 0x80:
            output.append((value & 0x7F) | 0x80)
            value >>= 7
        output.append(value)
    return bytes(output)


def _varint_decode(payload, count):
    output = np.empty(count, dtype=np.int64)
    offset = 0
    for index in range(count):
        value = 0
        shift = 0
        while True:
            if offset >= len(payload) or shift > 63:
                raise ValueError("invalid varint tail")
            byte = payload[offset]
            offset += 1
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
        output[index] = _zigzag_decode(value)
    if offset != len(payload):
        raise ValueError("trailing varint bytes")
    return output


def static_int_candidate(values, cap_limit):
    array = np.asarray(values, dtype=np.int32)
    flat = array.reshape(-1).astype(np.int64)
    center = int(np.median(flat)) if len(flat) else 0
    shifted = flat - center
    target = int(math.ceil(float(np.quantile(np.abs(shifted), 0.995)))) if len(shifted) else 3
    cap = min(cap_limit, max(3, target))
    escape = 2 * cap + 1
    in_range = np.abs(shifted) <= cap
    symbols = np.where(in_range, shifted + cap, escape).astype(np.int32)
    cdf = pmf_to_cdf(np.bincount(symbols, minlength=escape + 1))
    cdf_blob = zlib.compress(np.ascontiguousarray(cdf).tobytes(), 9)
    encoded = encode_static(symbols, cdf)
    tails = _varint_encode(shifted[~in_range].tolist())
    return cdf_blob + encoded + tails, {
        "shape": list(array.shape),
        "center": center,
        "cap": cap,
        "cdf_length": len(cdf_blob),
        "cdf_count": len(cdf),
        "rans_length": len(encoded),
        "tail_length": len(tails),
        "n_escape": int((~in_range).sum()),
        "n": len(flat),
    }


class PayloadReader:
    def __init__(self, streams, payload):
        self.streams = streams
        self.payload = payload

    def static_int(self, name):
        info = self.streams[name]
        start = int(info["offset"])
        end = start + int(info["length"])
        if start < 0 or end > len(self.payload) or info["kind"] != "static_int":
            raise ValueError("invalid static integer stream {}".format(name))
        blob = self.payload[start:end]
        cdf_end = int(info["cdf_length"])
        rans_end = cdf_end + int(info["rans_length"])
        cdf = np.frombuffer(zlib.decompress(blob[:cdf_end]), dtype=np.int32).copy()
        if len(cdf) != int(info["cdf_count"]):
            raise ValueError("CDF length mismatch")
        symbols = decode_static(blob[cdf_end:rans_end], cdf, int(info["n"]))
        cap = int(info["cap"])
        escape = 2 * cap + 1
        shifted = symbols.astype(np.int64) - cap
        mask = symbols == escape
        shifted[mask] = _varint_decode(blob[rans_end:], int(info["n_escape"]))
        result = shifted + int(info["center"])
        if result.size and (result.min() < np.iinfo(np.int32).min or result.max() > np.iinfo(np.int32).max):
            raise ValueError("decoded integer exceeds int32")
        return result.astype(np.int32).reshape(info["shape"])
