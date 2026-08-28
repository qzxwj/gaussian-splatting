import os
import sys
import tempfile

import numpy as np
from plyfile import PlyData, PlyElement

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rr_paper_codec import (
    PaperCodecConfig, build_explicit_hierarchy, compress_ply_v2,
    decompress_to_ply_v2, inspect_v2,
)
from utils.rr_codec import _read_model


def _make_correlated_ply(path, n=96):
    rng = np.random.default_rng(37)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += ["f_dc_{}".format(index) for index in range(3)]
    names += ["f_rest_{}".format(index) for index in range(45)]
    names += ["opacity", "scale_0", "scale_1", "scale_2"]
    names += ["rot_{}".format(index) for index in range(4)]
    dtype = [(name, "f4") for name in names]
    t = np.linspace(0, 1, n, dtype=np.float32)
    xyz = np.column_stack((4*t, np.sin(8*t), np.cos(5*t))).astype(np.float32)
    normals = np.zeros_like(xyz)
    dc = np.column_stack((t, 0.5*t, -0.25*t)).astype(np.float32)
    basis = rng.normal(scale=0.03, size=(4, 45))
    weights = np.column_stack((np.ones(n), t, t*t, np.sin(3*t)))
    rest = (weights @ basis).astype(np.float32)
    opacity = np.full((n, 1), 2.0, dtype=np.float32)
    scale = np.column_stack((-2.0 + 0.1*t, -2.1 + 0.1*t, -2.2 + 0.1*t)).astype(np.float32)
    rotation = np.zeros((n, 4), dtype=np.float32)
    rotation[:, 0] = 1.0
    matrix = np.concatenate((xyz, normals, dc, rest, opacity, scale, rotation), axis=1)
    elements = np.empty(n, dtype=dtype)
    elements[:] = list(map(tuple, matrix))
    PlyData([PlyElement.describe(elements, "vertex")]).write(path)
    return xyz


def test_rrgs2_round_trip_and_inspection():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        source_xyz = _make_correlated_ply(source)
        result = compress_ply_v2(
            source, stream,
            PaperCodecConfig(
                preset="quality", rvq_codebook_size=16,
                rvq_iterations=3, rvq_sample_size=512,
            ),
        )
        assert result["n_gaussians"] == len(source_xyz)
        decompress_to_ply_v2(stream, decoded)
        report = inspect_v2(stream)
        assert report["version"] == 2
        assert report["bitstream_bytes"] == os.path.getsize(stream)
        assert sum(report["component_bytes"].values()) == report["bitstream_bytes"]
        vertex = PlyData.read(decoded)["vertex"].data
        decoded_xyz = np.column_stack([vertex[name] for name in ("x", "y", "z")])
        # Output order is codec order, so use nearest-neighbour set distance.
        distance = np.linalg.norm(decoded_xyz[:, None, :] - source_xyz[None, :, :], axis=2)
        assert float(distance.min(axis=1).max()) < 2e-2
        assert np.isfinite(decoded_xyz).all()


def test_rrgs2_checksum_rejects_corruption():
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        _make_correlated_ply(source, n=32)
        compress_ply_v2(
            source, stream,
            PaperCodecConfig(rvq_codebook_size=8, rvq_iterations=2, rvq_sample_size=128),
        )
        with open(stream, "rb") as handle:
            payload = bytearray(handle.read())
        payload[-1] ^= 1
        damaged = os.path.join(directory, "damaged.rrgs")
        with open(damaged, "wb") as handle:
            handle.write(payload)
        try:
            inspect_v2(damaged)
        except ValueError as error:
            assert "checksum" in str(error)
        else:
            raise AssertionError("corrupted RRGS2 stream was accepted")


def test_rrgs2_qat_neural_context_round_trip():
    import torch
    from utils.rr_paper_qat import PaperAppearanceQAT, PaperQATConfig

    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        _make_correlated_ply(source, n=65)
        config = PaperCodecConfig(
            preset="aggressive", leaf_min_size=4, leaf_max_size=12,
            super_max_size=4, rvq_codebook_size=8,
            rvq_iterations=2, rvq_sample_size=128,
        )
        model = _read_model(source)
        hierarchy = build_explicit_hierarchy(model, config)
        order = hierarchy["order"]
        parent_original = np.full(len(order), -1, dtype=np.int64)
        child = hierarchy["parents"] >= 0
        parent_original[order[child]] = order[hierarchy["parents"][child]]
        kinds_original = np.empty(len(order), dtype=np.int64)
        kinds_original[order] = hierarchy["kinds"]
        features = torch.from_numpy(
            model["rest"].reshape(len(order), 3, 15).transpose(0, 2, 1)
        ).float()
        qat = PaperAppearanceQAT.initialize(
            features,
            torch.from_numpy(parent_original),
            torch.from_numpy(kinds_original),
            PaperQATConfig(preset="aggressive", codebook_size=8),
        )
        state = qat.export_state()
        removable = torch.nonzero(state["kinds"] == 2, as_tuple=False).squeeze(1)[:5]
        state["keep_logits"][removable] = -2.0
        result = compress_ply_v2(source, stream, config, paper_state=state)
        assert result["qat_state_used"] and result["neural_context"]
        assert result["learned_pruning"] and result["n_pruned"] == 5
        assert any(
            info["kind"] == "dynamic_context"
            for info in result["streams"].values()
        )
        header = decompress_to_ply_v2(stream, decoded)
        assert header["payload_sha256"] == result["payload_sha256"]
        vertex = PlyData.read(decoded)["vertex"].data
        assert len(vertex) == len(order) - 5
        original_index = np.rint(
            np.asarray(vertex["f_dc_0"]) * (len(order) - 1)
        ).astype(np.int64)
        expected_rest = (
            qat(features)["features_rest"].detach().transpose(1, 2)
            .reshape(len(order), 45).numpy()
        )
        decoded_rest = np.column_stack([
            np.asarray(vertex["f_rest_{}".format(index)]) for index in range(45)
        ])
        np.testing.assert_allclose(
            decoded_rest, expected_rest[original_index], atol=2e-5
        )


if __name__ == "__main__":
    test_rrgs2_round_trip_and_inspection()
    test_rrgs2_checksum_rejects_corruption()
    test_rrgs2_qat_neural_context_round_trip()
    print("all RRGS2 paper codec tests passed")
