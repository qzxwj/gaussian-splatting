"""Stage-1 Euclidean Representative-Residual grouping tests.

Checks: no crash, one rep per occupied group, labels follow clone/prune,
PLY roundtrip of rep_mask / group_id.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.grouping import (
    build_groups,
    group_size_stats,
    labels_are_consistent,
    repair_missing_representatives,
)


def _three_blobs(n_per=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    chunks = []
    blob_id = []
    for i, c in enumerate(centers):
        pts = c + 0.05 * torch.randn(n_per, 3, generator=g)
        chunks.append(pts)
        blob_id.append(torch.full((n_per,), i, dtype=torch.long))
    xyz = torch.cat(chunks, dim=0)
    blob_id = torch.cat(blob_id, dim=0)
    opacity = torch.full((xyz.shape[0],), 0.5)
    return xyz, opacity, blob_id


def test_three_blobs_partition():
    xyz, opacity, blob_id = _three_blobs()
    N = xyz.shape[0]
    rep_mask, group_id, rep_idx = build_groups(
        xyz, opacity, rep_ratio=3.0 / N, fps_candidates=N, min_opacity=0.01,
        knn_backend="exact",
    )
    assert labels_are_consistent(rep_mask, group_id, N)
    assert int(rep_mask.sum().item()) == 3
    assert int(group_id.max().item()) + 1 == 3
    assert rep_idx.numel() == 3
    # each group's members come from a single blob; reps sit inside that blob
    for g in range(3):
        members = torch.nonzero(group_id.long() == g, as_tuple=False).view(-1)
        blobs = blob_id[members].unique()
        assert blobs.numel() == 1, f"group {g} mixed blobs {blobs.tolist()}"
        rep = int(rep_idx[g].item())
        assert blob_id[rep] == blobs[0]
        assert int(rep_mask[rep].item()) == 1


def test_repair_after_dropping_rep():
    xyz, opacity, _ = _three_blobs()
    N = xyz.shape[0]
    rep_mask, group_id, _ = build_groups(
        xyz, opacity, rep_ratio=3.0 / N, fps_candidates=N, knn_backend="exact",
    )
    # drop all current reps
    keep = ~rep_mask.bool()
    xyz2 = xyz[keep]
    opacity2 = opacity[keep]
    group_id2 = group_id[keep]
    rep_mask2 = torch.zeros(xyz2.shape[0], dtype=torch.uint8)
    rep_mask2, group_id2, _ = repair_missing_representatives(
        xyz2, group_id2, rep_mask2, opacity2, min_opacity=0.01,
    )
    assert labels_are_consistent(rep_mask2, group_id2, xyz2.shape[0])
    assert int(rep_mask2.sum().item()) == 3


def test_clone_and_prune_keep_label_lengths():
    xyz, opacity, _ = _three_blobs()
    N = xyz.shape[0]
    rep_mask, group_id, _ = build_groups(
        xyz, opacity, rep_ratio=3.0 / N, fps_candidates=N, knn_backend="exact",
    )
    # clone first 5 points (densify inherit)
    clone = torch.arange(5)
    new_rep = torch.zeros(5, dtype=torch.uint8)
    new_gid = group_id[clone]
    xyz_c = torch.cat([xyz, xyz[clone]], dim=0)
    opacity_c = torch.cat([opacity, opacity[clone]], dim=0)
    rep_c = torch.cat([rep_mask, new_rep], dim=0)
    gid_c = torch.cat([group_id, new_gid], dim=0)
    assert labels_are_consistent(rep_c, gid_c, xyz_c.shape[0])

    # prune the original representatives; repair should restore one per group
    prune = rep_c.bool()
    keep = ~prune
    xyz_p = xyz_c[keep]
    opacity_p = opacity_c[keep]
    rep_p = rep_c[keep]
    gid_p = gid_c[keep]
    rep_p, gid_p, _ = repair_missing_representatives(
        xyz_p, gid_p, rep_p, opacity_p, min_opacity=0.01,
    )
    assert xyz_p.shape[0] == rep_p.shape[0] == gid_p.shape[0]
    assert labels_are_consistent(rep_p, gid_p, xyz_p.shape[0])


def test_ply_label_roundtrip():
    from plyfile import PlyData, PlyElement

    xyz, opacity, _ = _three_blobs()
    N = xyz.shape[0]
    rep_mask, group_id, _ = build_groups(
        xyz, opacity, rep_ratio=3.0 / N, fps_candidates=N, knn_backend="exact",
    )
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("rep_mask", "f4"), ("group_id", "f4")]
    arr = np.empty(N, dtype=dtype)
    xyz_np = xyz.numpy()
    arr["x"], arr["y"], arr["z"] = xyz_np[:, 0], xyz_np[:, 1], xyz_np[:, 2]
    arr["rep_mask"] = rep_mask.numpy().astype(np.float32)
    arr["group_id"] = group_id.numpy().astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "g.ply")
        PlyData([PlyElement.describe(arr, "vertex")]).write(path)
        el = PlyData.read(path).elements[0]
        mask_b = np.asarray(el["rep_mask"]).astype(np.uint8)
        gid_b = np.asarray(el["group_id"]).astype(np.int32)
    mask_t = torch.from_numpy(mask_b)
    gid_t = torch.from_numpy(gid_b)
    assert labels_are_consistent(mask_t, gid_t, N)
    assert torch.equal(mask_t, rep_mask)
    assert torch.equal(gid_t, group_id.long())


def test_group_size_stats():
    xyz, opacity, _ = _three_blobs()
    N = xyz.shape[0]
    _, group_id, _ = build_groups(
        xyz, opacity, rep_ratio=3.0 / N, fps_candidates=N, knn_backend="exact",
    )
    n_g, gmin, gmean, gmax = group_size_stats(group_id)
    assert n_g == 3
    assert gmin > 0
    assert gmax >= gmin
    assert abs(gmean * n_g - N) < 1e-3


def test_rasterizer_exposes_footprint_flag():
    from diff_gaussian_rasterization import GaussianRasterizationSettings
    assert "get_flag" in GaussianRasterizationSettings._fields
    assert "metric_map" in GaussianRasterizationSettings._fields


if __name__ == "__main__":
    test_three_blobs_partition()
    test_repair_after_dropping_rep()
    test_clone_and_prune_keep_label_lengths()
    test_ply_label_roundtrip()
    test_group_size_stats()
    test_rasterizer_exposes_footprint_flag()
    print("all grouping tests passed")
