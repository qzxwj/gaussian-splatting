"""Differentiable SH transform/RVQ used by RRGS2 quantization-aware training."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class PaperQATConfig:
    preset: str = "quality"
    codebook_size: int = 256
    temperature: float = 0.25
    commitment_weight: float = 0.25
    rate_sample_size: int = 16384

    @property
    def rank_stages_tolerance(self):
        return {
            "quality": (15, 4, 2e-3),
            "balanced": (12, 3, 1e-2),
            "aggressive": (8, 2, 3e-2),
        }[self.preset]


class PaperAppearanceQAT(nn.Module):
    """Shared SH transform plus root/representative/member residual VQ."""

    def __init__(
        self, config, mean, basis, parents, kinds, codebooks,
        context_state=None, keep_logits=None,
    ):
        super().__init__()
        self.config = config
        self.rank, self.stages, self.tolerance = config.rank_stages_tolerance
        self.register_buffer("mean", mean.float())
        self.register_buffer("basis", basis.float())
        self.register_buffer("parents", parents.long())
        self.register_buffer("kinds", kinds.long())
        self.codebooks = nn.Parameter(codebooks.float())
        if keep_logits is None:
            keep_logits = torch.full(
                (len(parents),), 2.0, device=parents.device, dtype=torch.float32
            )
        self.keep_logits = nn.Parameter(keep_logits.float())
        dimension = 3 * self.rank
        self.context_net = nn.Sequential(
            nn.Linear(dimension + 3, 64), nn.ReLU(),
            nn.Linear(64, self.stages * int(codebooks.shape[2])),
        )
        if context_state is not None:
            self.context_net.load_state_dict(context_state)

    @classmethod
    def initialize(cls, features_rest, parents, kinds, config):
        # Stored Gaussian layout is [N, 15, 3]; transform works on [N, 3, 15].
        values = features_rest.detach().transpose(1, 2).float()
        mean = values.mean(dim=0)
        centered = values - mean.unsqueeze(0)
        matrix = centered.reshape(-1, 15)
        sample_count = min(int(matrix.shape[0]), 65536)
        sample_index = torch.linspace(
            0, matrix.shape[0] - 1, sample_count, device=matrix.device
        ).round().long()
        _, _, vectors = torch.pca_lowrank(matrix[sample_index], q=15, center=False)
        rank, stages, _ = config.rank_stages_tolerance
        basis = vectors[:, :rank]
        latent = torch.einsum("nch,hr->ncr", centered, basis).reshape(values.shape[0], 3 * rank)
        codebook_size = min(config.codebook_size, max(2, int(values.shape[0])))
        codebooks = torch.zeros(
            (3, stages, codebook_size, 3 * rank),
            device=values.device, dtype=values.dtype,
        )
        decoded = torch.zeros_like(latent)
        for kind in range(3):
            indices = torch.nonzero(kinds == kind, as_tuple=False).squeeze(1)
            if not int(indices.numel()):
                continue
            prediction = torch.zeros_like(latent[indices])
            if kind:
                prediction = decoded[parents[indices]]
            residual = latent[indices] - prediction
            for stage in range(stages):
                positions = torch.linspace(
                    0, residual.shape[0] - 1, codebook_size,
                    device=values.device,
                ).round().long()
                codebook = residual[positions].clone()
                codebooks[kind, stage] = codebook
                assignment = cls._nearest(residual, codebook)
                selected = codebook[assignment]
                decoded[indices] += selected
                residual = residual - selected
            decoded[indices] += prediction
        return cls(config, mean, basis, parents, kinds, codebooks)

    @staticmethod
    def _nearest(values, codebook, chunk=16384):
        pieces = []
        for start in range(0, int(values.shape[0]), chunk):
            block = values[start:start + chunk]
            distance = (
                (block * block).sum(dim=1, keepdim=True)
                + (codebook * codebook).sum(dim=1).unsqueeze(0)
                - 2.0 * block @ codebook.T
            )
            pieces.append(distance.argmin(dim=1))
        return torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.long, device=values.device)

    @staticmethod
    def _ste_fp16(values):
        quantized = values.to(torch.float16).to(values.dtype)
        return values + (quantized - values).detach()

    def _context_forward(self, inputs):
        first = self.context_net[0]
        second = self.context_net[2]
        hidden = torch.nn.functional.linear(
            inputs, self._ste_fp16(first.weight), self._ste_fp16(first.bias)
        ).relu()
        return torch.nn.functional.linear(
            hidden, self._ste_fp16(second.weight), self._ste_fp16(second.bias)
        )

    def forward(self, features_rest, estimate_rate=True):
        values = features_rest.transpose(1, 2)
        mean = self.mean.to(torch.float16).to(values.dtype)
        basis = self.basis.to(torch.float16).to(values.dtype)
        centered = values - mean.unsqueeze(0)
        latent = torch.einsum("nch,hr->ncr", centered, basis).reshape(
            values.shape[0], 3 * self.rank
        )
        decoded = torch.zeros_like(latent)
        rate_bits = latent.new_zeros(())
        stage_count_bits = latent.new_zeros(())
        commitment = latent.new_zeros(())
        keep_probability = torch.sigmoid(self.keep_logits)
        keep_soft = torch.clamp(keep_probability * 1.2 - 0.1, 0.0, 1.0)
        # Roots and representatives are the explicit dependency backbone.
        # Only leaves are removable, so every retained child keeps its parent.
        keep_soft = torch.where(self.kinds <= 1, torch.ones_like(keep_soft), keep_soft)
        keep_hard = (keep_soft >= 0.5).to(keep_soft.dtype)
        keep_gate = keep_soft + (keep_hard - keep_soft).detach()
        stage_counts = torch.zeros(latent.shape[0], dtype=torch.int16, device=latent.device)
        for kind in range(3):
            indices = torch.nonzero(self.kinds == kind, as_tuple=False).squeeze(1)
            if not int(indices.numel()):
                continue
            prediction = torch.zeros_like(latent[indices])
            if kind:
                prediction = decoded[self.parents[indices]]
            target = latent[indices] - prediction
            residual = target
            reconstruction = torch.zeros_like(target)
            still_active = torch.ones(len(indices), dtype=torch.bool, device=latent.device)
            for stage in range(self.stages):
                codebook = self._ste_fp16(self.codebooks[kind, stage])
                assignment = self._nearest(
                    residual.detach(), codebook.detach()
                )
                selected = codebook[assignment]
                selected_st = residual + (selected - residual).detach()
                active_f = still_active.to(residual.dtype).unsqueeze(1)
                reconstruction = reconstruction + active_f * selected_st
                active_positions = torch.nonzero(
                    still_active, as_tuple=False
                ).squeeze(1)
                if estimate_rate and int(active_positions.numel()):
                    sample_count = min(
                        int(active_positions.numel()), self.config.rate_sample_size
                    )
                    if sample_count < int(active_positions.numel()):
                        sampled = active_positions[torch.randint(
                            int(active_positions.numel()), (sample_count,),
                            device=latent.device,
                        )]
                    else:
                        sampled = active_positions
                    sampled_residual = residual[sampled]
                    distance = (
                        (sampled_residual * sampled_residual).sum(dim=1, keepdim=True)
                        + (codebook * codebook).sum(dim=1).unsqueeze(0)
                        - 2.0 * sampled_residual @ codebook.T
                    )
                    soft_assignment = torch.softmax(
                        -distance / max(float(self.config.temperature), 1e-6), dim=1
                    )
                    hard_assignment = torch.nn.functional.one_hot(
                        assignment[sampled], num_classes=codebook.shape[0]
                    ).to(latent.dtype)
                    assignment_st = soft_assignment + (
                        hard_assignment - soft_assignment
                    ).detach()
                    kind_one_hot = torch.nn.functional.one_hot(
                        torch.full(
                            (sample_count,), kind, device=latent.device
                        ), num_classes=3,
                    ).to(latent.dtype)
                    context_logits = self._context_forward(torch.cat((
                        prediction[sampled].detach(), kind_one_hot
                    ), dim=1)).reshape(
                        sample_count, self.stages, self.codebooks.shape[2]
                    )[:, stage]
                    quantized_logits = torch.clamp(
                        torch.round(context_logits * 16.0), -128.0, 127.0
                    ) / 16.0
                    context_logits = context_logits + (
                        quantized_logits - context_logits
                    ).detach()
                    symbol_bits = -(
                        assignment_st
                        * (torch.nn.functional.log_softmax(
                            context_logits, dim=1
                        ) / math.log(2.0))
                    ).sum(dim=1)
                    rate_bits = rate_bits + (
                        symbol_bits * keep_soft[indices[sampled]]
                    ).sum() * (
                        float(active_positions.numel()) / float(sample_count)
                    )
                if bool(still_active.any()):
                    commitment = commitment + (
                        (selected[still_active] - residual[still_active].detach()).square().mean()
                        + self.config.commitment_weight
                        * (residual[still_active] - selected[still_active].detach()).square().mean()
                    )
                residual = target - reconstruction
                stage_counts[indices[still_active]] = stage + 1
                error = torch.sqrt(residual.detach().square().mean(dim=1))
                still_active = still_active & (error > self.tolerance)
            decoded[indices] = prediction + reconstruction
            if estimate_rate:
                counts = torch.bincount(
                    stage_counts[indices].long(), minlength=self.stages + 1
                ).to(latent.dtype)
                probability = (counts + 1.0) / (counts.sum() + counts.numel())
                stage_count_bits = stage_count_bits - keep_soft[indices].mean() * (
                    counts * torch.log2(probability)
                ).sum()
        reconstructed = torch.einsum(
            "ncr,hr->nch", decoded.reshape(values.shape[0], 3, self.rank), basis
        ) + mean.unsqueeze(0)
        return {
            "features_rest": reconstructed.transpose(1, 2).contiguous(),
            "rate_bits": rate_bits,
            "stage_count_bits": stage_count_bits,
            "fixed_side_bits": self.fixed_side_bits(latent, keep_soft)
            if estimate_rate else latent.new_zeros(()),
            "keep_gate": keep_gate,
            "active_probability": keep_soft,
            "commitment_loss": commitment / max(3 * self.stages, 1),
            "stage_counts": stage_counts,
        }

    def fixed_side_bits(self, reference, keep_probability):
        """Bits written verbatim for transform, VQ, context, and hierarchy."""
        fp16_values = (
            self.mean.numel() + self.basis.numel() + self.codebooks.numel()
            + sum(parameter.numel() for parameter in self.context_net.parameters())
        )
        representative_probability = keep_probability[self.kinds <= 1].sum()
        root_probability = keep_probability[self.kinds == 0].sum()
        hierarchy_bits = 8.0 * (representative_probability + root_probability)
        return reference.new_tensor(float(fp16_values * 16)) + hierarchy_bits

    def export_state(self):
        return {
            "preset": self.config.preset,
            "codebook_size": self.config.codebook_size,
            "temperature": self.config.temperature,
            "commitment_weight": self.config.commitment_weight,
            "rate_sample_size": self.config.rate_sample_size,
            "mean": self.mean.detach().cpu(),
            "basis": self.basis.detach().cpu(),
            "parents": self.parents.detach().cpu(),
            "kinds": self.kinds.detach().cpu(),
            "codebooks": self.codebooks.detach().cpu(),
            "keep_logits": self.keep_logits.detach().cpu(),
            "context_state": {
                key: value.detach().cpu()
                for key, value in self.context_net.state_dict().items()
            },
        }

    @classmethod
    def from_state(cls, state, device):
        config = PaperQATConfig(
            preset=state["preset"],
            codebook_size=int(state["codebook_size"]),
            temperature=float(state["temperature"]),
            commitment_weight=float(state["commitment_weight"]),
            rate_sample_size=int(state.get("rate_sample_size", 16384)),
        )
        return cls(
            config,
            state["mean"].to(device), state["basis"].to(device),
            state["parents"].to(device), state["kinds"].to(device),
            state["codebooks"].to(device),
            {key: value.to(device) for key, value in state["context_state"].items()},
            state.get("keep_logits", None).to(device)
            if state.get("keep_logits", None) is not None else None,
        )
