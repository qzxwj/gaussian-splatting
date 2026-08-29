"""Full-cloud DBSCAN geometry grouping tests."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from densification.spatial_grouping import build_spatial_groups


def _config():
    return {
        "dbscan": {
            "eps_s_mode": "fixed",
            "eps_spatial": 0.35,
            "eps_s_knn": 4,
            "eps_s_multiplier": 4.0,
            "eps_direction": 0.2,
            "eps_color": 0.2,
            "min_samples": 3,
        },
        "general": {"compute_cluster_stats": True},
    }


def _structured_blobs(n_per=20, seed=0, include_noise=False):
    generator = torch.Generator().manual_seed(seed)
    centers = torch.tensor(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]]
    )
    palette = torch.tensor(
        [[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]
    )
    xyzs, colors, scalings, rotations = [], [], [], []
    for index, center in enumerate(centers):
        xyzs.append(center + 0.04 * torch.randn(n_per, 3, generator=generator))
        colors.append(palette[index].repeat(n_per, 1))
        scalings.append(torch.tensor([0.8, 0.25, 0.2]).repeat(n_per, 1))
        rotation = torch.zeros(n_per, 4)
        rotation[:, 0] = 1.0
        rotations.append(rotation)
    if include_noise:
        xyzs.append(torch.tensor([[10.0, 10.0, 10.0]]))
        colors.append(torch.tensor([[0.8, 0.8, 0.0]]))
        scalings.append(torch.tensor([[0.8, 0.25, 0.2]]))
        rotations.append(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    return tuple(torch.cat(parts, dim=0) for parts in (xyzs, colors, scalings, rotations))


def test_structured_blobs_form_three_compact_groups():
    result = build_spatial_groups(*_structured_blobs(), config=_config())
    assert result.stats["n_dbscan_clusters"] == 3
    assert result.stats["n_geometry_groups"] == 3
    assert result.stats["n_noise"] == 0
    assert torch.equal(torch.unique(result.spatial_group_id), torch.arange(3, dtype=torch.int32))
    assert bool(result.spatial_is_cluster.all())


def test_noise_is_covered_by_singleton_group():
    inputs = _structured_blobs(include_noise=True)
    result = build_spatial_groups(*inputs, config=_config())
    n_points = int(inputs[0].shape[0])
    assert result.spatial_group_id.shape == (n_points,)
    assert bool((result.spatial_group_id >= 0).all())
    assert not bool(result.spatial_is_cluster[-1])
    assert result.stats["n_noise"] == 1
    assert result.stats["n_geometry_groups"] == 4
    assert int(torch.unique(result.spatial_group_id).numel()) == 4


def test_empty_cloud_has_valid_empty_assignment():
    result = build_spatial_groups(
        torch.empty(0, 3),
        torch.empty(0, 3),
        torch.empty(0, 3),
        torch.empty(0, 4),
        config=_config(),
    )
    assert result.spatial_group_id.dtype == torch.int32
    assert result.spatial_is_cluster.dtype == torch.bool
    assert result.stats["n_geometry_groups"] == 0
