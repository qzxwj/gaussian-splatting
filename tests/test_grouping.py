"""DBSCAN + polynomial SketchGS/PatchGS grouping tests."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.cluster_processing import detect_scaling_outliers_iqr
from utils.grouping import (
    build_sketch_patch_groups,
    group_size_stats,
    grouping_event_reason,
    labels_are_consistent,
)


def _config():
    return {
        "dbscan": {
            "eps_s_mode": "fixed",
            "eps_spatial": 0.35,
            "eps_direction": 0.2,
            "eps_color": 0.2,
            "min_samples": 3,
        },
        "polynomial_fitting": {
            "max_degree": 2,
            "mse_threshold": 0.02,
            "s_min": 5,
            "weight_scaling": 0.25,
            "weight_rotation": 0.25,
            "weight_opacity": 0.25,
            "weight_color": 0.25,
        },
        "adaptive_splitting": {
            "iqr_multiplier": 100.0,
            "max_recursion_depth": 2,
            "beta_residual": 0.5,
            "min_k": 2,
            "max_k": 4,
        },
        "general": {"compute_cluster_stats": True},
    }


def _structured_blobs(n_per=20, seed=0, include_noise=False):
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    xyzs, colors, scalings, rotations, opacities = [], [], [], [], []
    palette = torch.tensor([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]])
    for i, center in enumerate(centers):
        xyz = center + 0.04 * torch.randn(n_per, 3, generator=g)
        xyzs.append(xyz)
        colors.append(palette[i].repeat(n_per, 1))
        base_scale = torch.tensor([0.8, 0.25, 0.2]) + 0.02 * i
        scalings.append(
            torch.exp(torch.log(base_scale.repeat(n_per, 1)) + 0.01 * xyz[:, :1])
        )
        rot = torch.zeros(n_per, 4)
        rot[:, 0] = 1.0
        rotations.append(rot)
        opacities.append(0.6 + 0.05 * xyz[:, 0:1])
    if include_noise:
        xyzs.append(torch.tensor([[10.0, 10.0, 10.0]]))
        colors.append(torch.tensor([[0.8, 0.8, 0.0]]))
        scalings.append(torch.tensor([[0.8, 0.25, 0.2]]))
        rotations.append(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        opacities.append(torch.tensor([[0.6]]))
    return (
        torch.cat(xyzs, dim=0),
        torch.cat(colors, dim=0),
        torch.cat(scalings, dim=0),
        torch.cat(rotations, dim=0),
        torch.cat(opacities, dim=0),
    )


def test_structured_blobs_become_sketchgs_clusters():
    labels, cluster_id, info = build_sketch_patch_groups(*_structured_blobs(), config=_config())
    assert labels_are_consistent(labels, cluster_id, labels.numel())
    assert int(labels.sum().item()) == labels.numel()
    assert info["n_clusters"] == 3
    n_g, gmin, gmean, gmax = group_size_stats(cluster_id)
    assert n_g == 3
    assert gmin > 0
    assert gmax >= gmin
    assert abs(gmean * n_g - labels.numel()) < 1e-3


def test_noise_is_patchgs():
    labels, cluster_id, info = build_sketch_patch_groups(
        *_structured_blobs(include_noise=True), config=_config()
    )
    assert labels_are_consistent(labels, cluster_id, labels.numel())
    assert not bool(labels[-1])
    assert int(cluster_id[-1].item()) == -1
    assert info["n_patchgs"] >= 1


def test_iqr_scaling_outlier_detection():
    normal = torch.ones(20, 3)
    data = torch.cat([normal, torch.tensor([[8.0, 1.0, 1.0]])], dim=0)
    outliers = detect_scaling_outliers_iqr(data, multiplier=1.5)
    assert bool(outliers[-1])
    assert int(outliers[:-1].sum().item()) == 0


def test_ply_new_label_roundtrip():
    from plyfile import PlyData, PlyElement

    labels = np.array([1, 1, 0, 1], dtype=np.float32)
    cluster_id = np.array([0, 0, -1, 1], dtype=np.float32)
    arr = np.empty(
        4,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("is_sketchgs", "f4"),
            ("cluster_id", "f4"),
        ],
    )
    arr["x"] = np.arange(4)
    arr["y"] = 0
    arr["z"] = 0
    arr["is_sketchgs"] = labels
    arr["cluster_id"] = cluster_id
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "labels.ply")
        PlyData([PlyElement.describe(arr, "vertex")]).write(path)
        el = PlyData.read(path).elements[0]
        labels_back = torch.from_numpy(np.asarray(el["is_sketchgs"]).astype(np.float32)).bool()
        cluster_back = torch.from_numpy(np.asarray(el["cluster_id"]).astype(np.int32))
    assert labels_are_consistent(labels_back, cluster_back, 4)


def test_legacy_rep_group_fields_can_be_mapped():
    old_rep_mask = torch.tensor([1, 0, 0, 1], dtype=torch.uint8)
    old_group_id = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    is_sketchgs = torch.ones_like(old_rep_mask, dtype=torch.bool)
    cluster_id = old_group_id
    assert labels_are_consistent(is_sketchgs, cluster_id, 4)


def test_pruning_may_leave_valid_cluster_id_gaps():
    is_sketchgs = torch.tensor([True, True, False, True])
    cluster_id = torch.tensor([0, 2, -1, 5], dtype=torch.int32)
    assert labels_are_consistent(is_sketchgs, cluster_id, 4)

    keep = torch.tensor([True, False, True, True])
    assert labels_are_consistent(is_sketchgs[keep], cluster_id[keep], 3)

    invalid_patch_ids = torch.tensor([0, 2, 7, 5], dtype=torch.int32)
    assert not labels_are_consistent(is_sketchgs, invalid_patch_ids, 4)


def test_small_cluster_below_s_min_is_patchgs():
    config = _config()
    config["polynomial_fitting"]["s_min"] = 50
    labels, cluster_id, info = build_sketch_patch_groups(*_structured_blobs(), config=config)
    assert labels_are_consistent(labels, cluster_id, labels.numel())
    assert int(labels.sum().item()) == 0
    assert info["n_patchgs"] == labels.numel()


def test_smooth_low_variance_cluster_is_patchgs():
    g = torch.Generator().manual_seed(1)
    n = 80
    xyz = 0.03 * torch.randn(n, 3, generator=g)
    colors = 0.41 + 0.01 * torch.rand(n, 3, generator=g)
    scalings = torch.tensor([[0.05, 0.05, 0.05]]).repeat(n, 1)
    rotations = torch.zeros(n, 4)
    rotations[:, 0] = 1.0
    opacities = torch.full((n, 1), 0.5)
    config = _config()
    config["polynomial_fitting"]["mse_threshold"] = 0.03
    config["polynomial_fitting"]["s_min"] = 10
    labels, cluster_id, info = build_sketch_patch_groups(
        xyz, colors, scalings, rotations, opacities, config=config
    )
    assert labels_are_consistent(labels, cluster_id, n)
    assert int(labels.sum().item()) == 0
    assert info["n_patchgs"] == n


def test_grouping_event_schedules():
    assert grouping_event_reason("interval", 1000, 30_000, 1000, False) == "interval"
    assert grouping_event_reason("interval", 999, 30_000, 1000, True) is None
    assert grouping_event_reason("rps_event", 15_000, 30_000, 1000, False) is None
    assert grouping_event_reason("rps_event", 15_000, 30_000, 1000, True) == "rps_prune"
    assert grouping_event_reason("rps_event", 30_000, 30_000, 1000, False) == "final"
    assert (
        grouping_event_reason("rps_event", 30_000, 30_000, 1000, True)
        == "rps_prune+final"
    )
    assert grouping_event_reason("final", 29_999, 30_000, 1000, True) is None
    assert grouping_event_reason("final", 30_000, 30_000, 1000, False) == "final"

    try:
        grouping_event_reason("unknown", 1, 10, 1, False)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown schedules must be rejected")


if __name__ == "__main__":
    test_structured_blobs_become_sketchgs_clusters()
    test_noise_is_patchgs()
    test_iqr_scaling_outlier_detection()
    test_ply_new_label_roundtrip()
    test_legacy_rep_group_fields_can_be_mapped()
    test_pruning_may_leave_valid_cluster_id_gaps()
    test_small_cluster_below_s_min_is_patchgs()
    test_smooth_low_variance_cluster_is_patchgs()
    test_grouping_event_schedules()
    print("all grouping tests passed")
