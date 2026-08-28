from types import SimpleNamespace
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rr_schedule import (
    rr_qat_strength,
    rr_rate_weight,
    rr_training_stage,
    validate_rr_schedule,
)


def _args(**overrides):
    values = {
        "densify_until_iter": 15000,
        "rr_qat_from_iter": 15001,
        "rr_rate_from_iter": 20001,
        "rr_rate_warmup": 2000,
        "rr_lambda_rate": 1e-5,
        "rr_v3_rate_weight": 1.0,
        "rr_qat_warmup": 1000,
        "rr_mask_from_iter": 22001,
        "rr_codec": "rrgs3",
        "rr_entropy_assignment_from_iter": 20001,
        "iterations": 30000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_rr_schedule_boundaries():
    args = _args()
    validate_rr_schedule(args)
    expected = {
        14999: "structure",
        15000: "structure_finalize",
        15001: "qat_warmup",
        16000: "qat_warmup",
        16001: "qat",
        20000: "qat",
        20001: "ecvq_rate",
        22000: "ecvq_rate",
        22001: "ecvq_entropy_constrained",
        30000: "ecvq_entropy_constrained",
    }
    for iteration, stage in expected.items():
        assert rr_training_stage(iteration, args) == stage
    assert rr_rate_weight(20000, args) == 0.0
    assert rr_rate_weight(20001, args) == 0.0
    assert math.isclose(rr_rate_weight(22000, args), 1.0)
    assert math.isclose(rr_rate_weight(30000, args), 1.0)
    assert rr_qat_strength(15000, args) == 0.0
    assert rr_qat_strength(15001, args) == 0.0
    assert math.isclose(rr_qat_strength(16000, args), 1.0)
    assert rr_qat_strength(20000, args) == 1.0

    legacy = _args(rr_codec="paper", rr_qat_warmup=0, rr_mask_from_iter=20001)
    assert math.isclose(rr_rate_weight(22000, legacy), 1e-5)


def test_invalid_rr_schedules_fail():
    invalid = [
        {"rr_qat_from_iter": 15000},
        {"rr_rate_from_iter": 14000},
        {"rr_rate_from_iter": 30001},
        {"rr_rate_warmup": 10001},
        {"rr_qat_warmup": 6000},
        {"rr_mask_from_iter": 19000},
        {"rr_mask_from_iter": 30001},
    ]
    for overrides in invalid:
        try:
            validate_rr_schedule(_args(**overrides))
        except ValueError:
            continue
        raise AssertionError("invalid schedule was accepted: {}".format(overrides))


if __name__ == "__main__":
    test_rr_schedule_boundaries()
    test_invalid_rr_schedules_fail()
    print("all RR schedule tests passed")
