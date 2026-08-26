"""Unit tests for group-budget densification decisions."""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.three_axis_densification import (
    ThreeAxisConfig,
    build_three_axis_decision,
    has_active_geometry_groups,
)


def _config():
    return ThreeAxisConfig(
        min_samples=3,
        low_sps_quantile=0.3,
        low_sps_fraction=0.7,
        budget_ratio=0.25,
        budget_min=1,
        budget_max=4,
    )


def test_low_sps_real_group_gets_budgeted():
    n = 10
    group_id = torch.zeros(n, dtype=torch.int32)
    is_cluster = torch.ones(n, dtype=torch.bool)
    grads = torch.ones(n, 1)
    vcd = torch.full((n,), 10.0)
    sps = torch.tensor([0.0] * 8 + [0.8, 1.0])
    decision = build_three_axis_decision(
        group_id, is_cluster, grads, vcd, sps, 0.2, 5.0, _config()
    )
    assert int(decision.policy_mask.sum().item()) == 3
    assert decision.stats["n_low_sps_groups"] == 1
    assert decision.stats["n_budget_suppressed"] == 7
    assert bool(decision.policy_mask[-1])


def test_high_sps_distribution_and_noise_are_not_restricted():
    n = 10
    group_id = torch.arange(n, dtype=torch.int32)
    is_cluster = torch.zeros(n, dtype=torch.bool)
    grads = torch.ones(n, 1)
    vcd = torch.full((n,), 10.0)
    sps = torch.linspace(0.0, 1.0, n)
    decision = build_three_axis_decision(
        group_id, is_cluster, grads, vcd, sps, 0.2, 5.0, _config()
    )
    assert bool(decision.policy_mask.all())
    assert decision.stats["n_low_sps_groups"] == 0


def test_precheck_skips_groups_without_active_members():
    group_id = torch.zeros(5, dtype=torch.int32)
    is_cluster = torch.ones(5, dtype=torch.bool)
    grads = torch.zeros(5, 1)
    vcd = torch.full((5,), 10.0)
    assert not has_active_geometry_groups(
        group_id, is_cluster, grads, vcd, 0.2, 5.0, 3
    )


def test_equal_priority_uses_lowest_global_indices():
    n = 8
    group_id = torch.zeros(n, dtype=torch.int32)
    is_cluster = torch.ones(n, dtype=torch.bool)
    grads = torch.ones(n, 1)
    vcd = torch.full((n,), 10.0)
    sps = torch.zeros(n)
    decision = build_three_axis_decision(
        group_id, is_cluster, grads, vcd, sps, 0.2, 5.0, _config()
    )
    kept = torch.nonzero(decision.policy_mask, as_tuple=True)[0]
    assert kept.tolist() == [0, 1]


if __name__ == "__main__":
    test_low_sps_real_group_gets_budgeted()
    test_high_sps_distribution_and_noise_are_not_restricted()
    test_precheck_skips_groups_without_active_members()
    test_equal_priority_uses_lowest_global_indices()
    print("all three-axis densification tests passed")
