import math
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.pruning_executor import PruningExecutor
from utils.pruning_monitor import PruningMonitor
from utils.sps_computation import SPSComputer, frequency_weights


def pruning_config():
    return {
        "rps": {
            "enabled": True,
            "target_ratio": 0.1,
            "beta": 0.95,
            "check_interval": 1000,
            "max_refine_steps": 2000,
            "final_refine_steps": 1000,
            "monitor_views": 0,
        },
        "sps": {
            "lambda_spatial": 0.5,
            "lambda_frequency": 0.5,
            "gamma_frequency": 2.0,
            "gradient_views": 2,
        },
    }


def test_monitor_schedule():
    monitor = PruningMonitor(pruning_config(), 15_000, 30_000)
    monitor.initialize(1_000)
    assert monitor.n_target == 100
    assert monitor.should_check(15_000, 1_000)
    assert monitor.next_target(1_000, 15_000) == 550
    allowed, reason = monitor.should_prune(0.1, 15_000)
    assert allowed and reason == "initial"
    monitor.record_prune(15_000, 0.2)
    assert monitor.should_prune(0.18, 16_000) == (True, "recovered")
    assert monitor.next_target(104, 29_000) == 100


def test_exact_pruning_and_zero_case():
    executor = PruningExecutor()
    scores = torch.tensor([0.4, 0.1, 0.3, 0.2])
    mask, threshold = executor.prepare_pruning(scores, target_n=2)
    assert mask.tolist() == [False, True, False, True]
    assert math.isclose(threshold, 0.2, abs_tol=1e-6)
    empty_mask, empty_threshold = executor.prepare_pruning(scores, target_n=4)
    assert not bool(empty_mask.any())
    assert math.isnan(empty_threshold)


def test_executor_keeps_labels_aligned():
    class MockGaussians:
        def __init__(self):
            self._xyz = torch.arange(12).reshape(4, 3)
            self.is_sketchgs = torch.tensor([True, False, True, False])
            self.cluster_id = torch.tensor([0, -1, 1, -1], dtype=torch.int32)

        @property
        def get_xyz(self):
            return self._xyz

        def prune_points(self, mask):
            keep = ~mask
            self._xyz = self._xyz[keep]
            self.is_sketchgs = self.is_sketchgs[keep]
            self.cluster_id = self.cluster_id[keep]

    gaussians = MockGaussians()
    count = PruningExecutor().execute(
        gaussians, torch.tensor([False, True, False, True])
    )
    assert count == 2
    assert gaussians.get_xyz.shape[0] == 2
    assert gaussians.is_sketchgs.shape[0] == 2


def test_frequency_grid_and_sps_gradient_isolation():
    weights = frequency_weights(5, 8, 2.0, "cpu", torch.float32)
    assert weights.shape == (5, 5)
    assert weights[0, 0] == 0
    assert bool(torch.isfinite(weights).all())

    class Camera:
        image_height = 5
        image_width = 8
        alpha_mask = None
        original_image = torch.full((3, 5, 8), 0.25)

    class MockGaussians:
        def __init__(self):
            self._xyz = torch.nn.Parameter(torch.randn(4, 3))
            self._features_dc = torch.nn.Parameter(torch.randn(4, 1, 3))
            self._features_rest = torch.nn.Parameter(torch.randn(4, 2, 3))
            self._opacity = torch.nn.Parameter(torch.randn(4, 1))
            self._scaling = torch.nn.Parameter(torch.randn(4, 3))
            self._rotation = torch.nn.Parameter(torch.randn(4, 4))

        @property
        def get_xyz(self):
            return self._xyz

    gaussians = MockGaussians()
    parameters = SPSComputer._parameters(gaussians)
    for parameter in parameters:
        parameter.grad = torch.randn_like(parameter)
    original_grads = [parameter.grad.clone() for parameter in parameters]

    def mock_render(camera, model, pipe, background, **kwargs):
        value = sum(parameter.mean() for parameter in SPSComputer._parameters(model))
        image = torch.sigmoid(value).expand(3, camera.image_height, camera.image_width)
        return {"render": image}

    scores, stats = SPSComputer(pruning_config()).compute(
        gaussians, [Camera(), Camera()], mock_render, None, torch.zeros(3)
    )
    assert scores.shape == (4,)
    assert bool(torch.isfinite(scores).all())
    assert stats["gradient_views"] == 2
    for parameter, original in zip(parameters, original_grads):
        assert parameter.requires_grad
        assert torch.equal(parameter.grad, original)


if __name__ == "__main__":
    test_monitor_schedule()
    test_exact_pruning_and_zero_case()
    test_executor_keeps_labels_aligned()
    test_frequency_grid_and_sps_gradient_isolation()
    print("all pruning tests passed")
