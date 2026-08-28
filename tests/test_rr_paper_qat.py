import os
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.rr_paper_qat import PaperAppearanceQAT, PaperQATConfig
from compress import load_paper_state


def test_paper_qat_gradients_and_state():
    torch.manual_seed(23)
    n = 24
    features = torch.randn(n, 15, 3, requires_grad=True) * 0.05
    features.retain_grad()
    kinds = torch.tensor([0, 1, 1] + [2] * 21)
    parents = torch.tensor([-1, 0, 0] + [1] * 10 + [2] * 11)
    config = PaperQATConfig(
        preset="aggressive", codebook_size=8, rate_sample_size=5
    )
    model = PaperAppearanceQAT.initialize(features, parents, kinds, config)
    result = model(features)
    assert result["stage_count_bits"].item() > 0
    assert result["fixed_side_bits"].item() > 0
    assert result["keep_gate"].shape == (n,)
    loss = result["features_rest"].square().mean() + 1e-4 * result["rate_bits"] + result["commitment_loss"]
    loss.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert model.codebooks.grad is not None and torch.isfinite(model.codebooks.grad).all()
    assert model.keep_logits.grad is not None and torch.isfinite(model.keep_logits.grad).all()
    context_gradients = [
        parameter.grad for parameter in model.context_net.parameters()
    ]
    assert all(value is not None and torch.isfinite(value).all() for value in context_gradients)
    restored = PaperAppearanceQAT.from_state(model.export_state(), features.device)
    assert restored(features)["features_rest"].shape == features.shape
    with tempfile.TemporaryDirectory() as directory:
        torch.save(model.export_state(), os.path.join(directory, "rr_paper_state.pt"))
        loaded = load_paper_state(directory)
        assert isinstance(loaded["context_state"]["0.weight"], np.ndarray)


def test_paper_qat_only_skips_context_rate_graph():
    torch.manual_seed(29)
    n = 12
    features = (torch.randn(n, 15, 3) * 0.05).requires_grad_()
    kinds = torch.tensor([0, 1] + [2] * 10)
    parents = torch.tensor([-1, 0] + [1] * 10)
    model = PaperAppearanceQAT.initialize(
        features, parents, kinds,
        PaperQATConfig(preset="aggressive", codebook_size=4, rate_sample_size=3),
    )
    result = model(features, estimate_rate=False)
    assert result["rate_bits"].item() == 0.0
    assert result["stage_count_bits"].item() == 0.0
    assert result["fixed_side_bits"].item() == 0.0
    (result["features_rest"].square().mean() + result["commitment_loss"]).backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert all(parameter.grad is None for parameter in model.context_net.parameters())


if __name__ == "__main__":
    test_paper_qat_gradients_and_state()
    test_paper_qat_only_skips_context_rate_graph()
    print("all paper QAT tests passed")
