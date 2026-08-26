"""Polynomial fitting equivalence and reuse tests."""

from __future__ import annotations

import os
import sys
from unittest import mock

import numpy as np
import torch
from sklearn.linear_model import LinearRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import polynomial_fit
from utils.cluster_processing import process_cluster_recursive


def _inputs(n=64, seed=7):
    generator = torch.Generator().manual_seed(seed)
    xyz = torch.rand(n, 3, generator=generator) * 2.0 - 1.0
    scaling = torch.randn(n, 3, generator=generator)
    rotation = torch.randn(n, 4, generator=generator)
    opacity = torch.rand(n, 1, generator=generator)
    color = torch.rand(n, 3, generator=generator)
    return xyz, scaling, rotation, opacity, color


def _minmax_columns(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    lo = values.min(dim=0).values
    hi = values.max(dim=0).values
    rng = (hi - lo).clamp_min(eps)
    return (values - lo) / rng


def _reference_quality(inputs, max_degree):
    xyz, scaling, rotation, opacity, color = inputs
    xyz = _minmax_columns(xyz.float())
    rotation = polynomial_fit.canonicalize_quaternions(rotation.float())[:, :4]
    targets = torch.cat(
        [
            _minmax_columns(scaling.float()),
            _minmax_columns(rotation),
            _minmax_columns(opacity.float()),
            _minmax_columns(color.float()),
        ],
        dim=1,
    )
    features = polynomial_fit.generate_polynomial_features(xyz - 0.5, max_degree).numpy()
    targets_np = targets.numpy()
    n_points = int(xyz.shape[0])
    progression = []
    individual = []
    import math

    for degree in range(1, max_degree + 1):
        n_terms = math.comb(degree + 3, 3)
        if n_points <= n_terms:
            progression.append((degree, float("inf")))
            individual.append(
                {"scaling": float("inf"), "rotation": float("inf"),
                 "opacity": float("inf"), "color": float("inf")}
            )
            continue
        x_np = features[:, :n_terms]
        model = LinearRegression(fit_intercept=False)
        prediction = model.fit(x_np, targets_np).predict(x_np)
        squared_error = (targets_np - prediction) ** 2
        mses = {
            "scaling": float(np.mean(squared_error[:, 0:3])),
            "rotation": float(np.mean(squared_error[:, 3:7])),
            "opacity": float(np.mean(squared_error[:, 7:8])),
            "color": float(np.mean(squared_error[:, 8:])),
        }
        progression.append((degree, 0.25 * sum(mses.values())))
        individual.append(mses)
    finite = [mse for _, mse in progression if np.isfinite(mse)]
    assert finite, "reference fit produced no finite degree"
    best_index = int(np.argmin([mse if np.isfinite(mse) else np.inf for _, mse in progression]))
    return progression, individual[best_index]


def test_multi_output_fit_matches_previous_calculation():
    inputs = _inputs()
    expected_progression, expected_individual = _reference_quality(inputs, max_degree=3)
    actual = polynomial_fit.evaluate_cluster_quality(*inputs, max_degree=3)

    assert actual["best_degree"] == min(expected_progression, key=lambda item: item[1])[0]
    np.testing.assert_allclose(
        [mse for _, mse in actual["degree_progression"]],
        [mse for _, mse in expected_progression],
        rtol=1e-5,
        atol=1e-7,
    )
    for name, expected in expected_individual.items():
        np.testing.assert_allclose(
            actual["individual_mses"][name], expected, rtol=1e-5, atol=1e-7
        )


def test_polynomial_features_are_generated_once():
    inputs = _inputs(n=32)
    original = polynomial_fit.generate_polynomial_features
    with mock.patch.object(
        polynomial_fit, "generate_polynomial_features", wraps=original
    ) as generate:
        polynomial_fit.evaluate_cluster_quality(*inputs, max_degree=3)
    assert generate.call_count == 1


def test_recursive_processing_reuses_root_quality():
    inputs = _inputs(n=8)
    quality = {
        "best_mse": 0.01,
        "best_degree": 2,
        "individual_mses": {},
        "degree_progression": [],
    }
    with mock.patch(
        "utils.polynomial_fit.evaluate_cluster_quality",
        side_effect=AssertionError("root quality was recomputed"),
    ):
        result = process_cluster_recursive(
            *inputs,
            tau_max=0.1,
            max_degree=3,
            s_min=1,
            initial_quality=quality,
        )
    assert int(result["is_sketchgs"].sum().item()) == 8


if __name__ == "__main__":
    test_multi_output_fit_matches_previous_calculation()
    test_polynomial_features_are_generated_once()
    test_recursive_processing_reuses_root_quality()
    print("all polynomial fitting tests passed")
