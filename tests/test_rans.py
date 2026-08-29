"""Tests for rANS entropy coding."""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from compression.rans import decode_dynamic, decode_static, encode_dynamic, encode_static, pmf_to_cdf


def test_random_round_trip():
    rng = np.random.default_rng(19)
    probability = np.asarray([0.65, 0.2, 0.1, 0.04, 0.01])
    symbols = rng.choice(len(probability), size=10000, p=probability).astype(np.int32)
    cdf = pmf_to_cdf(np.bincount(symbols, minlength=len(probability)))
    first = encode_static(symbols, cdf, force_python=True)
    second = encode_static(symbols, cdf, force_python=True)
    assert first == second
    assert np.array_equal(decode_static(first, cdf, len(symbols), force_python=True), symbols)


def test_rejects_corruption():
    symbols = np.asarray([0, 1, 0, 2, 1, 0] * 20, dtype=np.int32)
    cdf = pmf_to_cdf([10, 5, 1])
    payload = encode_static(symbols, cdf, force_python=True)
    try:
        decode_static(payload[:-1], cdf, len(symbols), force_python=True)
    except ValueError:
        pass
    else:
        raise AssertionError("truncated payload was accepted")


def test_dynamic_round_trip():
    rng = np.random.default_rng(29)
    symbols = rng.integers(0, 4, size=1000, dtype=np.int32)
    cdfs = np.stack([
        pmf_to_cdf(rng.integers(1, 100, size=4)) for _ in range(len(symbols))
    ])
    payload = encode_dynamic(symbols, cdfs, force_python=True)
    assert np.array_equal(decode_dynamic(payload, cdfs, force_python=True), symbols)


if __name__ == "__main__":
    test_random_round_trip()
    test_rejects_corruption()
    test_dynamic_round_trip()
    print("all rANS tests passed")
