"""Tests for causal SH residual quantization-aware training."""

import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from compress import load_compression_state
from compression.causal_sh_residuals import CausalSHResidualQAT, SHResidualConfig


def _model(n=24):
    features = (torch.randn(n, 15, 3) * 0.05).requires_grad_()
    kinds = torch.tensor([0, 1, 1] + [2] * (n - 3))
    half = (n - 3) // 2
    parents = torch.tensor([-1, 0, 0] + [1] * half + [2] * (n - 3 - half))
    config = SHResidualConfig(codebook_size=8, rate_sample_size=5)
    return features, CausalSHResidualQAT.initialize(features, parents, kinds, config)


def test_final_qat_gradients_and_state():
    torch.manual_seed(23)
    features, model = _model()
    result = model(features)
    assert result["stage_count_bits"].item() > 0
    assert result["fixed_side_bits"].item() > 0
    loss = result["features_rest"].square().mean() + 1e-4 * result["rate_bits"] + result["commitment_loss"]
    loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert model.codebooks.grad is not None and torch.isfinite(model.codebooks.grad).all()
    assert model.keep_logits.grad is not None and torch.isfinite(model.keep_logits.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.context_net.parameters()
    )
    state = model.export_state()
    assert state["format"] == "causal_sh_residuals"
    assert state["version"] == 1
    restored = CausalSHResidualQAT.from_state(state, features.device)
    assert restored(features)["features_rest"].shape == features.shape
    with tempfile.TemporaryDirectory() as directory:
        torch.save(state, os.path.join(directory, "compression_state.pt"))
        loaded = load_compression_state(directory)
        assert isinstance(loaded["context_state"]["0.weight"], np.ndarray)


def test_qat_only_skips_rate_graph():
    torch.manual_seed(29)
    features, model = _model(12)
    result = model(features, estimate_rate=False)
    assert result["rate_bits"].item() == 0.0
    assert result["stage_count_bits"].item() == 0.0
    assert result["fixed_side_bits"].item() == 0.0
    (result["features_rest"].square().mean() + result["commitment_loss"]).backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert all(parameter.grad is None for parameter in model.context_net.parameters())


if __name__ == "__main__":
    test_final_qat_gradients_and_state()
    test_qat_only_skips_rate_graph()
    print("all causal SH residual QAT tests passed")
