"""Representative--Residual codec round-trip tests."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rr_codec import (
    QuantizationConfig, compress_ply, decompress_to_ply, restore_side_information,
)


def _make_ply(path, n=19):
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{index}" for index in range(3)]
    names += [f"f_rest_{index}" for index in range(45)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += [f"rot_{index}" for index in range(4)]
    names += ["geometry_group_id", "geometry_is_cluster"]
    dtype = [(name, "f4") for name in names]
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(n, 3)).astype(np.float32)
    normals = np.zeros((n, 3), np.float32)
    dc = rng.normal(scale=0.1, size=(n, 3)).astype(np.float32)
    dc[:, 0] = np.arange(n, dtype=np.float32) * 0.1
    rest = rng.normal(scale=0.02, size=(n, 45)).astype(np.float32)
    opacity = rng.normal(size=(n, 1)).astype(np.float32)
    scale = rng.normal(loc=-2.0, scale=0.2, size=(n, 3)).astype(np.float32)
    rotation = rng.normal(size=(n, 4)).astype(np.float32)
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    group = np.repeat(np.arange(3), [8, 8, 3]).astype(np.float32)[:, None]
    cluster = np.ones((n, 1), np.float32)
    matrix = np.concatenate((xyz, normals, dc, rest, opacity, scale, rotation, group, cluster), axis=1)
    elements = np.empty(n, dtype=dtype)
    elements[:] = list(map(tuple, matrix))
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
    return xyz


def test_rr_codec_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        original_xyz = _make_ply(source)
        result = compress_ply(source, stream, QuantizationConfig())
        assert result["bitstream_bytes"] > 0
        assert result["n_gaussians"] == len(original_xyz)
        decompress_to_ply(stream, decoded)
        vertex = PlyData.read(decoded)["vertex"].data
        assert len(vertex) == len(original_xyz)
        recovered_dc = np.asarray(vertex["f_dc_0"])
        recovered_xyz = np.column_stack([vertex[name] for name in ("x", "y", "z")])
        original_index = np.rint(recovered_dc / 0.1).astype(np.int64)
        assert np.array_equal(np.sort(original_index), np.arange(len(original_xyz)))
        error = np.linalg.norm(recovered_xyz - original_xyz[original_index], axis=1)
        assert float(error.max()) < 5e-4


def test_rr_codec_rejects_bad_magic():
    with tempfile.TemporaryDirectory() as directory:
        stream = os.path.join(directory, "bad.rrgs")
        with open(stream, "wb") as handle:
            handle.write(b"not-a-stream")
        try:
            decompress_to_ply(stream, os.path.join(directory, "bad.ply"))
        except ValueError as error:
            assert "RRGS" in str(error)
        else:
            raise AssertionError("bad bitstream was accepted")


def test_side_information_round_trip():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        model = os.path.join(directory, "model")
        _make_ply(source, n=19)
        side_information = {
            "cfg_args": "Namespace(white_background=True)",
            "exposure": {"view": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]},
        }
        compress_ply(source, stream, side_information=side_information)
        header = decompress_to_ply(stream, decoded)
        restore_side_information(header, model)
        with open(os.path.join(model, "cfg_args"), "r", encoding="utf-8") as handle:
            assert handle.read() == side_information["cfg_args"]
        assert os.path.isfile(os.path.join(model, "exposure.json"))


if __name__ == "__main__":
    test_rr_codec_round_trip()
    test_rr_codec_rejects_bad_magic()
    test_side_information_round_trip()
    print("all RR codec tests passed")
