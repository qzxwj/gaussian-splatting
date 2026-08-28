import os
import sys
import tempfile
import math

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tests.test_rr_paper_codec import _make_correlated_ply
from utils.rr_codec import _read_model
from utils.rr_ecvq import RRGS3Config, RRGS3QAT, scene_scale_floor_from_extent
from utils.rr_paper_codec import (
    PaperCodecConfig, build_explicit_hierarchy, hierarchy_from_qat_state,
)
from utils.rr_v3_codec import (
    compress_ply_v3, decompress_to_ply_v3, inspect_v3,
    resolve_local_scale_floor, resolve_xyz_normalizers,
)


def _make_qat(source, n):
    model = _read_model(source)
    hierarchy = build_explicit_hierarchy(
        model,
        PaperCodecConfig(leaf_min_size=4, leaf_max_size=12, super_max_size=4),
    )
    order = hierarchy["order"]
    parent_original = np.full(n, -1, dtype=np.int64)
    child = hierarchy["parents"] >= 0
    parent_original[order[child]] = order[hierarchy["parents"][child]]
    kinds_original = np.empty(n, dtype=np.int64)
    kinds_original[order] = hierarchy["kinds"]
    tensors = (
        torch.from_numpy(model["xyz"].astype(np.float32)),
        torch.from_numpy(model["scale"].astype(np.float32)),
        torch.from_numpy(model["rotation"].astype(np.float32)),
        torch.from_numpy(model["dc"].astype(np.float32)).unsqueeze(1),
        torch.from_numpy(model["rest"].astype(np.float32).reshape(n, 15, 3)),
        torch.from_numpy(model["opacity"].astype(np.float32)),
    )
    config = RRGS3Config(
        geometry_codebook_size=8, sh_codebook_size=8,
        patch_size=16, kmeans_iters=1, init_sample_size=64,
        rate_sample_size=64,
    )
    qat = RRGS3QAT.initialize(
        *tensors[:5], torch.from_numpy(parent_original),
        torch.from_numpy(kinds_original), config,
    )
    return model, tensors, qat


def test_rrgs3_gradients_timeline_and_masks():
    torch.manual_seed(41)
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        _make_correlated_ply(source, n=32)
        _, tensors, qat = _make_qat(source, 32)
        train_tensors = tuple(value.clone().requires_grad_(True) for value in tensors)
        nearest = qat(*train_tensors, update_index=True, rate_constrained=False)
        constrained = qat(*train_tensors, update_index=True, rate_constrained=True)
        assert nearest["bits"].item() > 0
        assert constrained["rate_loss"].item() > 0
        assert nearest["effective_gaussians"].item() == 32
        loss = (
            sum(value.square().mean() for value in constrained["proxy"].values())
            + constrained["vq_loss"] + constrained["rate_loss"]
            + 5e-4 * constrained["gs_mask_loss"]
            + 5e-3 * constrained["sh_mask_loss"]
            + 1e-4 * constrained["group_mask_loss"]
        )
        loss.backward()
        assert all(value.grad is not None and torch.isfinite(value.grad).all() for value in train_tensors)
        assert qat.gs_mask.grad is not None and torch.isfinite(qat.gs_mask.grad).all()
        assert qat.sh_mask.grad is not None and torch.isfinite(qat.sh_mask.grad).all()
        assert qat.leaf_mask.grad is not None and torch.isfinite(qat.leaf_mask.grad).all()
        assert all(q.codebook.grad is not None for q in qat.quantizers.values())
        assert all(q.logits.grad is not None for q in qat.quantizers.values())


def test_rrgs3_true_bitstream_round_trip_and_pruning():
    torch.manual_seed(43)
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        stream = os.path.join(directory, "model.rrgs")
        decoded = os.path.join(directory, "decoded.ply")
        source_xyz = _make_correlated_ply(source, n=40)
        _, tensors, qat = _make_qat(source, 40)
        qat(*tensors, update_index=True, rate_constrained=True)
        members = torch.nonzero(qat.kinds == 2, as_tuple=False).squeeze(1)[:5]
        qat.gs_mask.data[members] = -10.0
        qat.sh_mask.data[:, 2] = -10.0
        proxy_result = qat(*tensors, update_index=False, rate_constrained=True)
        state = qat.export_state()
        result = compress_ply_v3(source, stream, state)
        assert result["version"] == 3 and result["qat_state_used"]
        assert result["n_pruned"] == 5
        assert result["local_scale_floor"] > 0.0
        assert result["xyz_normalization"] == "group_max_abs_v1"
        assert result["xyz_coding"] == "fp16_residual_v1"
        header = decompress_to_ply_v3(stream, decoded)
        assert abs(float(header["local_scale_floor"]) - float(result["local_scale_floor"])) < 1e-12
        report = inspect_v3(stream)
        assert header["payload_sha256"] == result["payload_sha256"]
        assert report["bitstream_bytes"] == os.path.getsize(stream)
        assert sum(report["component_bytes"].values()) == report["bitstream_bytes"]
        decoded_model = _read_model(decoded)
        assert len(decoded_model["xyz"]) == len(source_xyz) - 5
        assert np.isfinite(decoded_model["xyz"]).all()
        # SH degree-3 block is physically omitted and decodes to zero.
        assert np.max(np.abs(decoded_model["rest"][:, 24:45])) == 0.0
        keep = (torch.sigmoid(qat.gs_mask) > qat.config.mask_threshold).numpy()
        keep[qat.kinds.numpy() <= 1] = True
        selected = np.flatnonzero(keep)
        inverse = np.full(40, -1, dtype=np.int64)
        inverse[selected] = np.arange(len(selected))
        reduced_parents = qat.parents.numpy()[selected].copy()
        child = reduced_parents >= 0
        reduced_parents[child] = inverse[reduced_parents[child]]
        hierarchy = hierarchy_from_qat_state({
            "parents": reduced_parents,
            "kinds": qat.kinds.numpy()[selected],
        }, len(selected))
        canonical = selected[hierarchy["order"]]
        expected = proxy_result["proxy"]
        np.testing.assert_allclose(
            decoded_model["xyz"], expected["xyz"].detach().numpy()[canonical],
            atol=2e-5,
        )
        np.testing.assert_allclose(
            decoded_model["dc"], expected["features_dc"].detach().numpy()[canonical, 0],
            atol=2e-5,
        )
        np.testing.assert_allclose(
            decoded_model["scale"],
            expected["log_scale"].detach().numpy()[canonical], atol=2e-5,
        )
        np.testing.assert_allclose(
            decoded_model["rest"], expected["features_rest"].detach().numpy()[canonical].reshape(-1, 45),
            atol=2e-5,
        )


def test_rrgs3_topology_reselection_group_gates_and_migration():
    torch.manual_seed(47)
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, "source.ply")
        _make_correlated_ply(source, n=72)
        _, tensors, qat = _make_qat(source, 72)
        qat(*tensors, update_index=True, rate_constrained=True)
        assert qat.validate_topology()
        snapshot = qat.topology_snapshot()

        # Make one old non-root representative deliberately poor and verify
        # that the public hard refresh performs a real exchange, not merely a
        # no-op that happens to preserve the invariants.
        old_representatives = qat._current_leaf_representatives()
        candidate_leaf = int(torch.nonzero(
            ~torch.isin(
                torch.arange(qat.leaf_mask.numel()), qat.root_leaf
            ), as_tuple=False,
        )[0].item())
        old_representative = int(old_representatives[candidate_leaf].item())
        perturbed = list(tensors)
        perturbed[0] = perturbed[0].clone()
        perturbed[0][old_representative] += 100.0
        qat.gs_mask.data[old_representative] = -10.0
        qat(*perturbed, update_index=True, rate_constrained=True)
        result = qat.reselect_representatives(
            *perturbed[:5], margin=0.01, rate_constrained=True
        )
        assert result["leaf_swaps"] >= 1 and result["rdo_improvement"] > 0.0
        assert int(qat._current_leaf_representatives()[candidate_leaf]) != old_representative
        assert qat.validate_topology()
        assert all(q.index_cache.numel() == 0 for q in qat.quantizers.values())
        qat.restore_topology(snapshot)
        qat.gs_mask.data[old_representative] = 0.0
        assert torch.equal(qat.parents, snapshot["parents"])
        assert torch.equal(qat.kinds, snapshot["kinds"])

        gates = qat.group_gates()
        nonroot_leaf = int(torch.nonzero(
            ~torch.isin(torch.arange(qat.leaf_mask.numel()), qat.root_leaf),
            as_tuple=False,
        )[0].item())
        qat.leaf_mask.data[nonroot_leaf] = -10.0
        gates = qat.group_gates()
        assert gates["point_gate"][qat.leaf_ids == nonroot_leaf].sum().item() == 0
        group_stream = os.path.join(directory, "group_model.rrgs")
        group_decoded = os.path.join(directory, "group_decoded.ply")
        deleted_points = int((qat.leaf_ids == nonroot_leaf).sum().item())
        group_result = compress_ply_v3(
            source, group_stream, qat.export_state()
        )
        assert group_result["n_pruned"] == deleted_points
        decompress_to_ply_v3(group_stream, group_decoded)
        assert len(_read_model(group_decoded)["xyz"]) == 72 - deleted_points
        if qat.super_mask.numel() > 1:
            qat.leaf_mask.data.zero_()
            qat.super_mask.data[1] = -10.0
            super_gates = qat.group_gates()
            assert super_gates["point_gate"][qat.super_ids == 1].sum().item() == 0
            assert bool((qat.kinds[qat.super_ids == 1] == 0).any())
            super_stream = os.path.join(directory, "super_model.rrgs")
            super_decoded = os.path.join(directory, "super_decoded.ply")
            proxy = qat(*tensors, update_index=True, rate_constrained=True)["proxy"]
            super_result = compress_ply_v3(
                source, super_stream, qat.export_state()
            )
            deleted_super = int((qat.super_ids == 1).sum().item())
            assert super_result["n_pruned"] == deleted_super
            decompress_to_ply_v3(super_stream, super_decoded)
            decoded_model = _read_model(super_decoded)
            assert len(decoded_model["xyz"]) == 72 - deleted_super
            keep = super_gates["point_gate"].detach().numpy() > 0.5
            selected = np.flatnonzero(keep)
            inverse = np.full(72, -1, dtype=np.int64)
            inverse[selected] = np.arange(len(selected))
            reduced_parents = qat.parents.numpy()[selected].copy()
            child = reduced_parents >= 0
            reduced_parents[child] = inverse[reduced_parents[child]]
            hierarchy = hierarchy_from_qat_state({
                "parents": reduced_parents,
                "kinds": qat.kinds.numpy()[selected],
            }, len(selected))
            canonical = selected[hierarchy["order"]]
            np.testing.assert_allclose(
                decoded_model["xyz"], proxy["xyz"].numpy()[canonical], atol=2e-5
            )
            np.testing.assert_allclose(
                decoded_model["dc"],
                proxy["features_dc"].numpy()[canonical, 0], atol=2e-5,
            )
        root_leaf = int(qat.root_leaf[0].item())
        qat.leaf_mask.data[root_leaf] = -10.0
        assert qat.group_gates()["leaf_gate"][root_leaf].item() == 1.0

        old_state = qat.export_state()
        for key in (
            "leaf_ids", "super_ids", "root_leaf", "leaf_mask", "super_mask"
        ):
            old_state.pop(key)
        migrated = RRGS3QAT.from_state(old_state, torch.device("cpu"))
        assert migrated.validate_topology()
        assert migrated.leaf_mask.numel() > 0 and migrated.super_mask.numel() > 0

        # Under-represented/misallocated descendants make both their leaf and
        # containing supergroup structurally ineligible for deletion.
        protected_state = qat.export_state()
        protected_point = int(torch.nonzero(
            qat.leaf_ids == nonroot_leaf, as_tuple=False
        )[0].item())
        protected_state["state_ids"][protected_point] = 1
        protected = RRGS3QAT.from_state(protected_state, torch.device("cpu"))
        protected.leaf_mask.data[nonroot_leaf] = -10.0
        protected_super = int(protected.super_ids[protected_point].item())
        protected.super_mask.data[protected_super] = -10.0
        protected_gates = protected.group_gates()
        assert protected_gates["leaf_gate"][nonroot_leaf].item() == 1.0
        assert protected_gates["super_gate"][protected_super].item() == 1.0


def _degenerate_hierarchy(n=6, parent_log_scale=-20.0, parent_rotation=None):
    xyz = torch.zeros(n, 3)
    xyz[1:] = torch.tensor([1.0, 0.0, 0.0])
    log_scale = torch.full((n, 3), -2.0)
    log_scale[0] = float(parent_log_scale)
    rotation = torch.zeros(n, 4)
    rotation[:, 0] = 1.0
    if parent_rotation is not None:
        rotation[0] = parent_rotation
    parents = torch.full((n,), -1, dtype=torch.long)
    kinds = torch.full((n,), 2, dtype=torch.long)
    kinds[0] = 0
    kinds[1] = 1
    parents[1] = 0
    parents[2:] = 1
    dc = torch.zeros(n, 1, 3)
    rest = torch.zeros(n, 15, 3)
    opacity = torch.zeros(n, 1)
    config = RRGS3Config(
        geometry_codebook_size=4, sh_codebook_size=4,
        patch_size=8, kmeans_iters=1, init_sample_size=16,
        rate_sample_size=16,
    )
    qat = RRGS3QAT.initialize(
        xyz, log_scale, rotation, dc, rest, parents, kinds, config,
    )
    tensors = (xyz, log_scale, rotation, dc, rest, opacity)
    return qat, tensors


def _assert_proxy_finite(proxy):
    for name, value in proxy.items():
        assert torch.isfinite(value).all(), name


def test_rrgs3_qat_proxy_finite_under_degenerate_parents():
    cases = (
        {"parent_log_scale": -20.0, "parent_rotation": None},
        {"parent_log_scale": 20.0, "parent_rotation": None},
        {"parent_log_scale": -2.0, "parent_rotation": torch.zeros(4)},
    )
    for case in cases:
        qat, tensors = _degenerate_hierarchy(**case)
        train_tensors = tuple(
            value.clone().requires_grad_(True) for value in tensors
        )
        result = qat(*train_tensors, update_index=True, rate_constrained=True)
        _assert_proxy_finite(result["proxy"])
        assert torch.isfinite(result["vq_loss"])
        assert torch.isfinite(result["rate_loss"])
        assert float(qat.scale_floor.item()) > 0.0
        loss = (
            sum(value.square().mean() for value in result["proxy"].values())
            + result["vq_loss"] + result["rate_loss"]
        )
        loss.backward()
        assert torch.isfinite(loss)
        for value in train_tensors:
            if value.grad is not None:
                assert torch.isfinite(value.grad).all()


def test_rrgs3_level_xyz_normalization_weighted_loss_and_warmup():
    qat, tensors = _degenerate_hierarchy(parent_log_scale=-20.0)
    assert qat.uses_group_xyz_normalization
    assert qat.xyz_coding == "fp16_residual_v1"
    assert bool((qat.rep_xyz_scales > 0).all())
    assert bool((qat.member_xyz_scales > 0).all())
    assert "rep_xyz" not in qat.quantizers
    assert "member_xyz" not in qat.quantizers

    exact = qat(
        *tensors, update_index=True, rate_constrained=False,
        quantization_strength=0.0, masks_enabled=False,
    )
    torch.testing.assert_close(exact["proxy"]["xyz"], tensors[0])
    torch.testing.assert_close(
        exact["proxy"]["scaling"], torch.exp(tensors[1])
    )
    assert exact["gs_mask_loss"].item() == 0.0
    assert exact["sh_mask_loss"].item() == 0.0
    assert exact["group_mask_loss"].item() == 0.0

    hard = qat(
        *tensors, update_index=False, rate_constrained=True,
        quantization_strength=1.0, masks_enabled=True,
    )
    counts = {"rep": int((qat.kinds == 1).sum()), "member": int((qat.kinds == 2).sum())}
    numerator = 0.0
    denominator = 0
    for name, value in hard["vq_stream_losses"].items():
        prefix, attr = name.split("_", 1)
        if attr == "xyz":
            continue
        count = counts[prefix] * qat.ATTR_DIMS[attr]
        numerator += float(value) * count
        denominator += count
    assert math.isclose(
        float(hard["vq_loss"]), numerator / denominator, rel_tol=1e-6
    )
    assert torch.isfinite(hard["xyz_world_rmse"])


def test_rrgs3_from_state_without_scale_floor_stays_finite():
    qat, tensors = _degenerate_hierarchy(parent_log_scale=-20.0)
    qat(*tensors, update_index=True, rate_constrained=True)
    state = qat.export_state()
    state.pop("scale_floor")
    restored = RRGS3QAT.from_state(state, torch.device("cpu"))
    result = restored(*tensors, update_index=True, rate_constrained=True)
    _assert_proxy_finite(result["proxy"])
    assert float(restored.scale_floor.item()) > 0.0

    legacy_state = qat.export_state()
    legacy_state.pop("xyz_normalization")
    legacy_state.pop("xyz_normalizers")
    legacy_state.pop("rep_xyz_scales")
    legacy_state.pop("member_xyz_scales")
    legacy = RRGS3QAT.from_state(legacy_state, torch.device("cpu"))
    assert not legacy.uses_level_xyz_normalization
    legacy_result = legacy(*tensors, update_index=True, rate_constrained=True)
    _assert_proxy_finite(legacy_result["proxy"])


def test_rrgs3_missing_header_floor_uses_new_formula():
    xyz = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float32)
    expected = scene_scale_floor_from_extent(4.0)
    floor = resolve_local_scale_floor({}, xyz)
    assert abs(floor - expected) < 1e-12
    assert floor > 1e-6
    assert abs(resolve_local_scale_floor({"local_scale_floor": 0.25}, xyz) - 0.25) < 1e-12
    np.testing.assert_allclose(
        resolve_xyz_normalizers({
            "xyz_normalization": "level_max_abs_v1",
            "xyz_normalizers": [2.0, 0.5],
        }), np.array([2.0, 0.5], dtype=np.float32),
    )
    assert resolve_xyz_normalizers({}) is None


if __name__ == "__main__":
    test_rrgs3_gradients_timeline_and_masks()
    test_rrgs3_true_bitstream_round_trip_and_pruning()
    test_rrgs3_topology_reselection_group_gates_and_migration()
    test_rrgs3_qat_proxy_finite_under_degenerate_parents()
    test_rrgs3_level_xyz_normalization_weighted_loss_and_warmup()
    test_rrgs3_from_state_without_scale_floor_stays_finite()
    test_rrgs3_missing_header_floor_uses_new_formula()
    print("all RRGS3 tests passed")
