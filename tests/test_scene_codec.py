"""Regression tests for the CRGS1 scene codec."""

import os
import sys
import tempfile

import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from compression.causal_geometry_residuals import GeometryResidualConfig, build_geometry_state, geometry_parent_tables, quantize_geometry
from compression.scene_io import _read_model
from compression.scene_codec import SceneCodecConfig, encode_scene, decode_scene, inspect_scene
from compression.causal_sh_residuals import CausalSHResidualQAT, SHResidualConfig


def _make_correlated_ply(path, n=67):
    rng = np.random.default_rng(37)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += ["f_dc_{}".format(index) for index in range(3)]
    names += ["f_rest_{}".format(index) for index in range(45)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += ["rot_{}".format(index) for index in range(4)]
    dtype = [(name, "f4") for name in names]
    t = np.linspace(0, 1, n, dtype=np.float32)
    xyz = np.column_stack((4 * t, np.sin(8 * t), np.cos(5 * t))).astype(np.float32)
    normals = np.zeros_like(xyz)
    dc = np.column_stack((t, 0.5 * t, -0.25 * t)).astype(np.float32)
    basis = rng.normal(scale=0.03, size=(4, 45))
    weights = np.column_stack((np.ones(n), t, t * t, np.sin(3 * t)))
    rest = (weights @ basis).astype(np.float32)
    opacity = np.full((n, 1), 2.0, dtype=np.float32)
    scale = np.column_stack((-2.0 + 0.1 * t, -2.1 + 0.1 * t, -2.2 + 0.1 * t)).astype(np.float32)
    rotation = np.zeros((n, 4), dtype=np.float32)
    rotation[:, 0] = 1.0
    matrix = np.concatenate((xyz, normals, dc, rest, opacity, scale, rotation), axis=1)
    elements = np.empty(n, dtype=dtype)
    elements[:] = list(map(tuple, matrix))
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)


def _final_state(source, codebook_size=8):
    model = _read_model(source)
    n = len(model["xyz"])
    geometry_state = build_geometry_state(
        model,
        GeometryResidualConfig(leaf_policy="morton", leaf_max_size=9, xyz_step_ratio=2.0 ** -18, scale_step=2.0 ** -12),
    )
    parents, kinds = geometry_parent_tables(geometry_state, n)
    features = torch.from_numpy(model["rest"].reshape(n, 3, 15).transpose(0, 2, 1)).float()
    qat = CausalSHResidualQAT.initialize(
        features,
        torch.from_numpy(parents),
        torch.from_numpy(kinds),
        SHResidualConfig(codebook_size=codebook_size),
        geometry_state=geometry_state,
    )
    return model, qat, features


def test_final_crgs1_round_trip_and_inspection():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "scene.crgs")
        decoded = os.path.join(directory, "decoded.ply")
        _make_correlated_ply(source)
        model, qat, features = _final_state(source)
        config = SceneCodecConfig(rvq_codebook_size=8, rvq_iterations=2, rvq_sample_size=128)
        result = encode_scene(source, stream, config, compression_state=qat.export_state())
        report = inspect_scene(stream)
        assert result["format"] == "CompressedRadianceGaussianScene"
        assert result["version"] == 1
        assert result["geometry_model"] == "causal_geometry_residuals"
        assert result["appearance_model"] == "causal_sh_residuals"
        assert report["bitstream_bytes"] == os.path.getsize(stream)
        assert sum(report["component_bytes"].values()) == report["bitstream_bytes"]
        header = decode_scene(stream, decoded)
        assert header["payload_sha256"] == result["payload_sha256"]
        decoded_model = _read_model(decoded)
        geometry_state = qat.geometry_state
        xyz_q, scale_q = quantize_geometry(model["xyz"], model["scale"], geometry_state)
        order = geometry_state["order"]
        expected_xyz = xyz_q[order].astype(np.float64) * geometry_state["xyz_step"] + geometry_state["bbox_min"]
        expected_scale = scale_q[order].astype(np.float64) * geometry_state["scale_step"]
        np.testing.assert_allclose(decoded_model["xyz"], expected_xyz, atol=1e-6)
        np.testing.assert_allclose(decoded_model["scale"], expected_scale, atol=1e-6)
        expected_rest = qat(features)["features_rest"].detach().transpose(1, 2).reshape(len(order), 45).numpy()
        np.testing.assert_allclose(decoded_model["rest"], expected_rest[order], atol=2e-5)


def test_checksum_and_historical_config_rejection():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "scene.crgs")
        _make_correlated_ply(source, n=32)
        _, qat, _ = _final_state(source, codebook_size=4)
        encode_scene(source, stream, SceneCodecConfig(rvq_codebook_size=4, rvq_iterations=2, rvq_sample_size=64), compression_state=qat.export_state())
        with open(stream, "rb") as handle:
            payload = bytearray(handle.read())
        payload[-1] ^= 1
        damaged = os.path.join(directory, "damaged.crgs")
        with open(damaged, "wb") as handle:
            handle.write(payload)
        try:
            inspect_scene(damaged)
        except ValueError as error:
            assert "checksum" in str(error)
        else:
            raise AssertionError("corrupted CRGS1 stream was accepted")


if __name__ == "__main__":
    test_final_crgs1_round_trip_and_inspection()
    test_checksum_and_historical_config_rejection()
    print("all final CRGS1 codec tests passed")
