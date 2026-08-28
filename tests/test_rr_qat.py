import os
import sys
import tempfile

import numpy as np
import torch
from plyfile import PlyData

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rr_qat import (
    RRQATConfig, _laplace_cdf, _quat_exp, _quat_log,
    build_hierarchical_rr_qat_proxy, build_rr_qat_proxy,
)
from utils.rr_codec import (
    QuantizationConfig, _read_model, _write_ply, compress_ply, decompress_to_ply,
)
from utils.rr_paper_codec import (
    PaperCodecConfig, build_explicit_hierarchy, compress_ply_v2,
    decompress_to_ply_v2,
)


def test_rr_qat_forward_and_backward():
    torch.manual_seed(7)
    n = 7
    xyz = torch.randn(n, 3, requires_grad=True)
    log_scale = (torch.randn(n, 3) - 2.0).requires_grad_()
    rotation = torch.randn(n, 4, requires_grad=True)
    features_dc = torch.randn(n, 1, 3, requires_grad=True)
    features_rest = torch.randn(n, 3, 3, requires_grad=True)
    opacity = torch.randn(n, 1, requires_grad=True)
    group_id = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.long)
    is_representative = torch.tensor([True, False, False, False, True, True, False])
    config = RRQATConfig(
        xyz_absolute_bits=12,
        xyz_residual_step=1e-3,
        scale_step=2e-3,
        rotation_step=2e-3,
        opacity_step=2e-3,
        feature_step=2e-3,
        rate_sample_size=4,
    )

    proxy, rate = build_rr_qat_proxy(
        xyz, log_scale, rotation, features_dc, features_rest, opacity,
        group_id, is_representative, config,
    )
    assert proxy["xyz"].shape == xyz.shape
    assert proxy["rotation"].shape == rotation.shape
    assert torch.allclose(
        torch.linalg.vector_norm(proxy["rotation"], dim=1),
        torch.ones(n), atol=1e-5,
    )
    assert torch.isfinite(rate["bits_per_gaussian"])

    objective = (
        proxy["xyz"].square().mean()
        + proxy["scaling"].mean()
        + proxy["rotation"].square().mean()
        + proxy["features_dc"].square().mean()
        + proxy["features_rest"].square().mean()
        + proxy["opacity_raw"].square().mean()
        + 1e-5 * rate["bits_per_gaussian"]
    )
    objective.backward()
    for parameter in (xyz, log_scale, rotation, features_dc, features_rest, opacity):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_extreme_laplace_and_zero_quaternion_gradients_are_finite():
    values = torch.tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    cdf = _laplace_cdf(values, torch.ones_like(values))
    cdf.sum().backward()
    assert torch.isfinite(cdf).all()
    assert torch.isfinite(values.grad).all()

    identity = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]], requires_grad=True
    )
    tangent = _quat_log(identity)
    reconstructed = _quat_exp(tangent)
    (tangent.square().sum() + reconstructed.square().sum()).backward()
    assert torch.isfinite(tangent).all()
    assert torch.isfinite(reconstructed).all()
    assert torch.isfinite(identity.grad).all()


def test_qat_only_proxy_skips_rate_graph():
    torch.manual_seed(13)
    n = 6
    xyz = torch.randn(n, 3, requires_grad=True)
    scale = torch.randn(n, 3, requires_grad=True)
    rotation = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]] * n, requires_grad=True
    )
    dc = torch.randn(n, 1, 3, requires_grad=True)
    rest = torch.randn(n, 3, 3, requires_grad=True)
    opacity = torch.randn(n, 1, requires_grad=True)
    proxy, rate = build_rr_qat_proxy(
        xyz, scale, rotation, dc, rest, opacity,
        torch.tensor([0, 0, 1, 1, 2, 2]),
        torch.tensor([True, False, True, False, True, False]),
        RRQATConfig(rate_sample_size=2),
        estimate_rate=False,
    )
    assert rate["bits_per_gaussian"].item() == 0.0
    objective = sum(value.square().mean() for value in proxy.values())
    objective.backward()
    for parameter in (xyz, scale, rotation, dc, rest, opacity):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_qat_forward_matches_codec_decoder():
    torch.manual_seed(11)
    n = 7
    xyz = torch.randn(n, 3)
    log_scale = torch.randn(n, 3) - 2.0
    rotation = torch.nn.functional.normalize(torch.randn(n, 4), dim=1)
    features_dc = torch.randn(n, 1, 3) * 0.01
    features_dc[:, 0, 0] = torch.arange(n, dtype=torch.float32) * 0.25
    features_rest = torch.randn(n, 3, 3) * 0.01
    opacity = torch.randn(n, 1)
    group_id = torch.tensor([0, 0, 0, 1, 1, 2, 2], dtype=torch.long)
    representatives = torch.tensor([False, True, False, True, False, False, True])
    qat_config = RRQATConfig(
        xyz_absolute_bits=14,
        xyz_residual_step=2e-4,
        scale_step=3e-4,
        rotation_step=2e-4,
        opacity_step=1e-3,
        feature_step=1e-3,
    )
    proxy, _ = build_rr_qat_proxy(
        xyz, log_scale, rotation, features_dc, features_rest, opacity,
        group_id, representatives, qat_config,
    )

    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        _write_ply(
            source,
            xyz.numpy(),
            features_dc[:, 0, :].numpy(),
            features_rest.transpose(1, 2).reshape(n, -1).numpy(),
            opacity.numpy(),
            log_scale.numpy(),
            rotation.numpy(),
            group_id.numpy(),
            np.ones(n, dtype=bool),
            group_id.numpy(),
            representatives.numpy(),
            True,
        )
        compress_ply(source, stream, QuantizationConfig(
            xyz_absolute_bits=qat_config.xyz_absolute_bits,
            xyz_residual_step=qat_config.xyz_residual_step,
            scale_step=qat_config.scale_step,
            rotation_step=qat_config.rotation_step,
            opacity_step=qat_config.opacity_step,
            feature_step=qat_config.feature_step,
        ))
        decompress_to_ply(stream, decoded)
        vertex = PlyData.read(decoded)["vertex"].data
        original_index = np.rint(np.asarray(vertex["f_dc_0"]) / 0.25).astype(np.int64)
        decoded_xyz = np.column_stack([vertex[name] for name in ("x", "y", "z")])
        decoded_scale = np.column_stack([vertex[name] for name in ("scale_0", "scale_1", "scale_2")])
        decoded_rotation = np.column_stack([vertex[f"rot_{index}"] for index in range(4)])
        np.testing.assert_allclose(decoded_xyz, proxy["xyz"].detach().numpy()[original_index], atol=2e-5)
        np.testing.assert_allclose(decoded_scale, torch.log(proxy["scaling"]).detach().numpy()[original_index], atol=2e-5)
        np.testing.assert_allclose(decoded_rotation, proxy["rotation"].detach().numpy()[original_index], atol=2e-5)


def test_hierarchical_qat_geometry_matches_rrgs2_decoder():
    torch.manual_seed(41)
    n = 33
    xyz = torch.randn(n, 3)
    log_scale = torch.randn(n, 3) * 0.2 - 2.0
    rotation = torch.nn.functional.normalize(torch.randn(n, 4), dim=1)
    features_dc = torch.zeros(n, 1, 3)
    features_dc[:, 0, 0] = torch.arange(n, dtype=torch.float32) * 0.25
    features_rest = torch.randn(n, 15, 3) * 0.01
    opacity = torch.full((n, 1), 2.0)
    codec_config = PaperCodecConfig(
        preset="quality", leaf_min_size=4, leaf_max_size=8,
        super_max_size=3, rvq_codebook_size=8,
        rvq_iterations=2, rvq_sample_size=128,
    )
    settings = codec_config.values
    qat_config = RRQATConfig(
        xyz_absolute_bits=settings["xyz_bits"],
        xyz_residual_step=settings["xyz_residual_step"],
        scale_step=settings["scale_step"],
        rotation_step=settings["rotation_step"],
        opacity_step=settings["opacity_step"],
        feature_step=settings["dc_step"],
    )
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        group_id = np.arange(n, dtype=np.int64)
        _write_ply(
            source, xyz.numpy(), features_dc[:, 0].numpy(),
            features_rest.transpose(1, 2).reshape(n, -1).numpy(),
            opacity.numpy(), log_scale.numpy(), rotation.numpy(), group_id,
            np.zeros(n, dtype=bool), group_id, np.ones(n, dtype=bool), False,
        )
        hierarchy = build_explicit_hierarchy(_read_model(source), codec_config)
        order = hierarchy["order"]
        parent_original = np.full(n, -1, dtype=np.int64)
        child = hierarchy["parents"] >= 0
        parent_original[order[child]] = order[hierarchy["parents"][child]]
        kinds_original = np.empty(n, dtype=np.int64)
        kinds_original[order] = hierarchy["kinds"]
        proxy, _ = build_hierarchical_rr_qat_proxy(
            xyz, log_scale, rotation, features_dc, features_rest, opacity,
            torch.from_numpy(parent_original), torch.from_numpy(kinds_original),
            qat_config,
        )
        compress_ply_v2(source, stream, codec_config)
        decompress_to_ply_v2(stream, decoded)
        vertex = PlyData.read(decoded)["vertex"].data
        original_index = np.rint(np.asarray(vertex["f_dc_0"]) / 0.25).astype(np.int64)
        decoded_xyz = np.column_stack([vertex[name] for name in ("x", "y", "z")])
        decoded_scale = np.column_stack([
            vertex[name] for name in ("scale_0", "scale_1", "scale_2")
        ])
        decoded_rotation = np.column_stack([
            vertex["rot_{}".format(index)] for index in range(4)
        ])
        np.testing.assert_allclose(
            decoded_xyz, proxy["xyz"].detach().numpy()[original_index], atol=5e-5
        )
        np.testing.assert_allclose(
            decoded_scale,
            torch.log(proxy["scaling"]).detach().numpy()[original_index], atol=3e-5,
        )
        np.testing.assert_allclose(
            decoded_rotation,
            proxy["rotation"].detach().numpy()[original_index], atol=3e-5,
        )


if __name__ == "__main__":
    test_rr_qat_forward_and_backward()
    test_extreme_laplace_and_zero_quaternion_gradients_are_finite()
    test_qat_only_proxy_skips_rate_graph()
    test_qat_forward_matches_codec_decoder()
    test_hierarchical_qat_geometry_matches_rrgs2_decoder()
