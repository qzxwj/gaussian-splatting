"""Four-state classification and bounded-group tests."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.four_state_structure import (
    FourStateConfig,
    FourStateTracker,
    UNDER_REPRESENTED,
    MISALLOCATED,
    REASONABLE,
    REDUNDANT,
    build_four_state_decision,
)
from utils.structure_groups import bounded_visibility_partition


def test_visibility_partition_is_bounded_and_total():
    n = 23
    raw = torch.zeros(n, dtype=torch.int32)
    xyz = torch.stack((torch.arange(n).float(), torch.zeros(n), torch.zeros(n)), dim=1)
    signatures = torch.tensor([0b0011] * 12 + [0b1100] * 11, dtype=torch.int64)
    group_id, is_cluster, stats = bounded_visibility_partition(
        raw, xyz, signatures, min_size=3, max_size=6, min_jaccard=0.5
    )
    counts = torch.bincount(group_id.long())
    assert bool(is_cluster.all())
    assert int(counts.max()) <= 6
    assert int(counts.sum()) == n
    assert stats["visibility_refined"]


def test_high_error_high_redundancy_recycles_without_densify():
    config = FourStateConfig(
        error_quantile=0.5,
        redundancy_ratio=0.25,
        ema_decay=0.0,
        stability_events=1,
        recycle_per_group=1,
        prune_ratio=0.5,
    )
    tracker = FourStateTracker(config)
    group_id = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    is_cluster = torch.ones(8, dtype=torch.bool)
    error = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.1, 0.1, 0.0, 0.0])
    sps = torch.tensor([0.1, 0.8, 0.7, 0.6, 0.05, 0.8, 0.7, 0.6])
    verified = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.bool)
    decision = build_four_state_decision(
        group_id, is_cluster, error, sps, verified, tracker
    )
    assert int(decision.point_state[0]) == MISALLOCATED
    assert int(decision.point_state[4]) == REDUNDANT
    assert not bool(decision.policy_mask[:4].any())
    assert decision.donor_indices.tolist() == [0]
    assert int(decision.recipient_indices[0]) == 1
    assert bool(decision.prune_mask[4])


def test_all_four_states_follow_error_x_redundancy_axes():
    tracker = FourStateTracker(FourStateConfig(
        error_quantile=0.5,
        redundancy_ratio=0.25,
        ema_decay=0.0,
        stability_events=1,
        prune_ratio=1.0,
    ))
    group_id = torch.arange(4).repeat_interleave(4)
    is_cluster = torch.ones(16, dtype=torch.bool)
    error = torch.tensor(
        [0.9] * 4 + [0.8] * 4 + [0.2] * 4 + [0.1] * 4
    )
    sps = torch.linspace(0.0, 1.0, 16)
    verified = torch.zeros(16, dtype=torch.bool)
    verified[4] = True
    verified[12] = True
    decision = build_four_state_decision(
        group_id, is_cluster, error, sps, verified, tracker
    )
    expected = [UNDER_REPRESENTED, MISALLOCATED, REASONABLE, REDUNDANT]
    assert [int(decision.point_state[index * 4]) for index in range(4)] == expected
    assert bool(decision.policy_mask[:4].all())
    assert not bool(decision.policy_mask[4:].any())


if __name__ == "__main__":
    test_visibility_partition_is_bounded_and_total()
    test_high_error_high_redundancy_recycles_without_densify()
    test_all_four_states_follow_error_x_redundancy_axes()
    print("all four-state tests passed")
