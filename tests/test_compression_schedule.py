"""Tests for the compression training schedule."""

from types import SimpleNamespace
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from compression.training_schedule import compression_qat_strength, compression_rate_weight, compression_training_stage, validate_compression_schedule


def _args(**overrides):
    values = {
        "densify_until_iter": 15000,
        "compression_qat_from_iter": 15001,
        "compression_qat_warmup": 3000,
        "compression_rate_from_iter": 23001,
        "compression_rate_warmup": 3000,
        "compression_lambda_rate": 1e-6,
        "iterations": 30000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_final_schedule_boundaries():
    args = _args()
    validate_compression_schedule(args)
    expected = {
        14999: "structure",
        15000: "structure_finalize",
        15001: "qat_warmup",
        18000: "qat_warmup",
        18001: "qat",
        23000: "qat",
        23001: "rate_warmup",
        26000: "rate_warmup",
        26001: "rate_full",
        30000: "rate_full",
    }
    for iteration, stage in expected.items():
        assert compression_training_stage(iteration, args) == stage
    assert compression_qat_strength(15000, args) == 0.0
    assert compression_qat_strength(15001, args) == 0.0
    assert math.isclose(compression_qat_strength(18000, args), 1.0)
    assert compression_rate_weight(23000, args) == 0.0
    assert compression_rate_weight(23001, args) == 0.0
    assert math.isclose(compression_rate_weight(26000, args), 1e-6)
    assert math.isclose(compression_rate_weight(30000, args), 1e-6)


def test_invalid_schedules_fail():
    invalid = [
        {"compression_qat_from_iter": 15000},
        {"compression_rate_from_iter": 14000},
        {"compression_rate_from_iter": 30001},
        {"compression_rate_warmup": 7001},
        {"compression_qat_warmup": 8002},
    ]
    for overrides in invalid:
        try:
            validate_compression_schedule(_args(**overrides))
        except ValueError:
            continue
        raise AssertionError("invalid schedule was accepted: {}".format(overrides))


if __name__ == "__main__":
    test_final_schedule_boundaries()
    test_invalid_schedules_fail()
    print("all compression schedule tests passed")
