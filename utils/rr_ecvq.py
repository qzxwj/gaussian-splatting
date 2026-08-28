"""RRGS3 end-to-end Representative--Residual ECVQ.

This module follows the useful parts of RDO-Gaussian's training recipe while
keeping the representation explicit.  Roots are a high-quality dependency
backbone; representatives and members code residuals from their decoded
parent.  Every residual attribute has a learned entropy-constrained vector
quantizer and the renderer sees the exact decoded proxy through STE.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from utils.rr_qat import (
    _quat_conjugate,
    _quat_exp,
    _quat_log,
    _quat_multiply,
    _quat_normalize,
    _quat_to_matrix,
)


@dataclass(frozen=True)
class RRGS3Config:
    geometry_codebook_size: int = 8192
    sh_codebook_size: int = 4096
    patch_size: int = 16384
    kmeans_iters: int = 3
    init_sample_size: int = 65536
    rate_sample_size: int = 65536
    commitment_weight: float = 0.25
    mask_threshold: float = 0.1
    xyz_lmbda: float = 256.0
    scale_lmbda: float = 32768.0
    rotation_lmbda: float = 256.0
    dc_lmbda: float = 256.0
    sh1_lmbda: float = 256.0
    sh2_lmbda: float = 256.0
    sh3_lmbda: float = 256.0

    @classmethod
    def from_args(cls, args):
        return cls(
            geometry_codebook_size=args.rr_geometry_codebook_size,
            sh_codebook_size=args.rr_sh_codebook_size,
            patch_size=args.rr_vq_patch_size,
            kmeans_iters=args.rr_vq_kmeans_iters,
            init_sample_size=args.rr_vq_init_sample_size,
            rate_sample_size=args.rr_rate_sample_size,
            commitment_weight=args.rr_vq_commitment_weight,
            mask_threshold=args.rr_mask_threshold,
            xyz_lmbda=args.rr_vq_xyz_lmbda,
            scale_lmbda=args.rr_vq_scale_lmbda,
            rotation_lmbda=args.rr_vq_rotation_lmbda,
            dc_lmbda=args.rr_vq_dc_lmbda,
            sh1_lmbda=args.rr_vq_sh1_lmbda,
            sh2_lmbda=args.rr_vq_sh2_lmbda,
            sh3_lmbda=args.rr_vq_sh3_lmbda,
        )

    def validate(self):
        for name in ("geometry_codebook_size", "sh_codebook_size"):
            value = int(getattr(self, name))
            if value < 2 or value > 16384:
                raise ValueError("{} must be in [2, 16384]".format(name))
        if self.patch_size < 1 or self.init_sample_size < 2:
            raise ValueError("RRGS3 patch/sample sizes must be positive")
        if self.kmeans_iters < 0:
            raise ValueError("rr_vq_kmeans_iters cannot be negative")
        if not math.isfinite(float(self.commitment_weight)) or self.commitment_weight < 0:
            raise ValueError("rr_vq_commitment_weight must be finite and non-negative")
        if not 0.0 < self.mask_threshold < 1.0:
            raise ValueError("rr_mask_threshold must be in (0, 1)")
        for name in (
            "xyz_lmbda", "scale_lmbda", "rotation_lmbda", "dc_lmbda",
            "sh1_lmbda", "sh2_lmbda", "sh3_lmbda",
        ):
            if not math.isfinite(float(getattr(self, name))) or getattr(self, name) <= 0:
                raise ValueError("{} must be positive and finite".format(name))

    def as_dict(self):
        return asdict(self)


# FP16 STE overflows at 65504.  Residuals and codebooks stay inside this
# slightly tighter bound so quantization cannot inject Inf into the proxy.
RRGS3_LOG_SCALE_MIN = -12.0
RRGS3_LOG_SCALE_MAX = 8.0
RRGS3_FP16_SAFE = 6.5e4
RRGS3_SCALE_FLOOR_DIVISOR = float(1 << 14)


def scene_scale_floor_from_extent(extent):
    return max(float(extent), 1e-8) / RRGS3_SCALE_FLOOR_DIVISOR


def scene_scale_floor(xyz):
    span = xyz.detach().amax(dim=0) - xyz.detach().amin(dim=0)
    return xyz.new_tensor(scene_scale_floor_from_extent(span.max().clamp_min(1e-8)))


def scale_denominator(log_scale, scale_floor):
    if torch.is_tensor(scale_floor):
        floor = scale_floor.to(device=log_scale.device, dtype=log_scale.dtype)
    else:
        floor = log_scale.new_tensor(float(scale_floor))
    return torch.exp(
        log_scale.clamp(RRGS3_LOG_SCALE_MIN, RRGS3_LOG_SCALE_MAX)
    ).clamp_min(floor)


def level_xyz_normalizers(xyz, rotation, parents, kinds):
    """One bounded, world-distance-preserving scalar per hierarchy level.

    Parent Gaussian scale describes splat footprint, not parent/child spacing.
    Using it as a coordinate unit makes otherwise ordinary displacements grow
    to 1e4--1e5.  A single maximum absolute displacement per level keeps the
    coordinates in [-1, 1] while preserving Euclidean nearest-neighbour order.
    """
    rotation = _quat_normalize(rotation)
    fallback = scene_scale_floor(xyz)
    values = []
    for kind in (1, 2):
        idx = torch.nonzero(kinds == kind, as_tuple=False).squeeze(1)
        if not int(idx.numel()):
            values.append(fallback)
            continue
        parent = parents[idx]
        matrix = _quat_to_matrix(rotation[parent])
        local = torch.bmm(
            (xyz[idx] - xyz[parent]).unsqueeze(1), matrix
        ).squeeze(1)
        normalizer = local.detach().abs().amax().clamp_min(fallback)
        values.append(normalizer)
    return torch.stack(values).float()


def group_xyz_normalizers(
    xyz, rotation, parents, kinds, leaf_ids, super_ids,
):
    """Per-supergroup/per-leaf coordinate units for accurate shared VQ."""
    rotation = _quat_normalize(rotation)
    fallback = scene_scale_floor(xyz)
    outputs = []
    for kind, group_ids in ((1, super_ids), (2, leaf_ids)):
        idx = torch.nonzero(kinds == kind, as_tuple=False).squeeze(1)
        n_groups = int(group_ids.max().item()) + 1
        scales = torch.zeros(n_groups, device=xyz.device, dtype=xyz.dtype)
        if int(idx.numel()):
            parent = parents[idx]
            matrix = _quat_to_matrix(rotation[parent])
            local = torch.bmm(
                (xyz[idx] - xyz[parent]).unsqueeze(1), matrix
            ).squeeze(1)
            magnitude = local.detach().abs().amax(dim=1)
            scales.scatter_reduce_(
                0, group_ids[idx], magnitude, reduce="amax", include_self=True
            )
        outputs.append(scales.clamp_min(fallback).float())
    return outputs[0], outputs[1]


def clamp_fp16_values(values):
    limit = RRGS3_FP16_SAFE
    return torch.nan_to_num(
        values, nan=0.0, posinf=limit, neginf=-limit
    ).clamp(-limit, limit)


def _sample_rows(values, amount):
    if int(values.shape[0]) <= amount:
        return values
    # Evenly-spaced initialization is deterministic across resumed runs.
    index = torch.linspace(
        0, values.shape[0] - 1, amount, device=values.device
    ).round().long()
    return values[index]


def _nearest(values, codebook, patch_size, rate_bits=None, lmbda=1.0):
    pieces = []
    for block in values.split(patch_size, dim=0):
        distance = torch.cdist(block.float(), codebook.float(), p=2)
        if rate_bits is not None:
            distance = distance + rate_bits.float().unsqueeze(0) / float(lmbda)
        pieces.append(distance.argmin(dim=1))
    if not pieces:
        return torch.empty(0, dtype=torch.long, device=values.device)
    return torch.cat(pieces)


class ECVQ(nn.Module):
    """One learned categorical vector quantizer with cached assignments."""

    def __init__(
        self, codebook, logits, lmbda, patch_size, commitment_weight=0.25,
    ):
        super().__init__()
        self.codebook = nn.Parameter(clamp_fp16_values(codebook.float()))
        self.logits = nn.Parameter(logits.float())
        self.lmbda = float(lmbda)
        self.patch_size = int(patch_size)
        self.commitment_weight = float(commitment_weight)
        self.register_buffer("index_cache", torch.empty(0, dtype=torch.long))

    @classmethod
    @torch.no_grad()
    def initialize(cls, values, codebook_size, lmbda, config):
        sample = clamp_fp16_values(
            _sample_rows(values.detach().float(), config.init_sample_size)
        )
        size = min(int(codebook_size), max(2, int(sample.shape[0])))
        positions = torch.linspace(
            0, sample.shape[0] - 1, size, device=sample.device
        ).round().long()
        codebook = sample[positions].clone()
        counts = torch.ones(size, device=sample.device)
        for _ in range(config.kmeans_iters):
            assignment = _nearest(sample, codebook, config.patch_size)
            counts = torch.bincount(assignment, minlength=size).float()
            sums = torch.zeros_like(codebook)
            sums.index_add_(0, assignment, sample)
            live = counts > 0
            codebook[live] = clamp_fp16_values(
                sums[live] / counts[live].unsqueeze(1)
            )
        logits = torch.log((counts + 1.0) / (counts.sum() + float(size)))
        return cls(
            clamp_fp16_values(codebook), logits, lmbda, config.patch_size,
            config.commitment_weight,
        )

    def symbol_bits(self):
        return -torch.log_softmax(self.logits, dim=0) / math.log(2.0)

    def _fp16_codebook(self):
        with torch.no_grad():
            self.codebook.copy_(clamp_fp16_values(self.codebook.detach()))
        safe = clamp_fp16_values(self.codebook)
        quantized = safe.to(torch.float16).to(self.codebook.dtype)
        return safe + (quantized - safe).detach()

    @torch.no_grad()
    def assignment_cost(self, values, rate_constrained):
        if not int(values.shape[0]):
            return values.new_empty((0,))
        safe_values = clamp_fp16_values(values.detach())
        codebook = clamp_fp16_values(self.codebook.detach()).to(
            torch.float16
        ).to(values.dtype)
        bits = self.symbol_bits().detach()
        index = _nearest(
            safe_values, codebook, self.patch_size,
            bits if rate_constrained else None, self.lmbda,
        )
        distortion = torch.linalg.vector_norm(
            safe_values - codebook[index], dim=1
        )
        return distortion + bits[index] / self.lmbda

    def forward(self, values, update_index, rate_constrained, strength=1.0):
        bits_per_symbol = self.symbol_bits()
        codebook_q = self._fp16_codebook()
        safe_values = clamp_fp16_values(values)
        cache_valid = int(self.index_cache.numel()) == int(safe_values.shape[0])
        if update_index or not cache_valid:
            with torch.no_grad():
                index = _nearest(
                    safe_values.detach(), codebook_q.detach(), self.patch_size,
                    bits_per_symbol.detach() if rate_constrained else None,
                    self.lmbda,
                )
            self.index_cache = index
        else:
            index = self.index_cache
        selected = codebook_q[index]
        # The reconstruction gradient goes to the source Gaussian.  The
        # codebook is optimized by the explicit VQ term below, as in RDO.
        strength = float(strength)
        decoded = safe_values + strength * (selected - safe_values).detach()
        if int(safe_values.numel()):
            vq_numerator = (
                (selected - safe_values.detach()).square().sum()
                + self.commitment_weight
                * (safe_values - selected.detach()).square().sum()
            )
            vq_count = int(safe_values.numel())
            vq_loss = vq_numerator / float(vq_count)
        else:
            vq_numerator = safe_values.sum()
            vq_count = 0
            vq_loss = vq_numerator
        return (
            decoded, bits_per_symbol[index], vq_loss, index,
            vq_numerator, vq_count,
        )

    @torch.no_grad()
    def reactivate_codewords(self, probability_threshold=1e-5):
        probability = torch.softmax(self.logits, dim=0)
        live = probability >= probability_threshold
        dead = ~live
        if not bool(dead.any()) or not bool(live.any()):
            return 0
        live_indices = torch.nonzero(live, as_tuple=False).squeeze(1)
        chosen = live_indices[torch.multinomial(
            probability[live] / probability[live].sum(), int(dead.sum()),
            replacement=True,
        )]
        noise = torch.randn_like(self.codebook[dead]) * 1e-4
        self.codebook[dead] = self.codebook[chosen] + noise
        self.logits[dead] = self.logits[chosen]
        return int(dead.sum().item())

    def export_state(self):
        return {
            "codebook": self.codebook.detach().cpu(),
            "logits": self.logits.detach().cpu(),
            "lmbda": self.lmbda,
            "patch_size": self.patch_size,
            "commitment_weight": self.commitment_weight,
            "index_cache": self.index_cache.detach().cpu(),
        }

    @classmethod
    def from_state(cls, state, device):
        result = cls(
            state["codebook"].to(device), state["logits"].to(device),
            state["lmbda"], state["patch_size"],
            state.get("commitment_weight", 0.25),
        )
        result.index_cache = state.get(
            "index_cache", torch.empty(0, dtype=torch.long)
        ).to(device)
        return result


def _hard_ste_mask(logits, threshold):
    soft = torch.sigmoid(logits)
    hard = (soft > threshold).to(soft.dtype)
    return soft, soft + (hard - soft).detach()


def _derive_hierarchy_ids(parents, kinds):
    """Derive stable leaf/super IDs from one valid RR dependency graph."""
    device = parents.device
    representatives = torch.nonzero(kinds <= 1, as_tuple=False).squeeze(1)
    roots = torch.nonzero(kinds == 0, as_tuple=False).squeeze(1)
    if not int(representatives.numel()) or not int(roots.numel()):
        raise ValueError("RRGS3 hierarchy requires representatives and roots")
    leaf_ids = torch.empty_like(parents)
    leaf_ids[representatives] = torch.arange(
        representatives.numel(), device=device, dtype=torch.long
    )
    members = torch.nonzero(kinds == 2, as_tuple=False).squeeze(1)
    leaf_ids[members] = leaf_ids[parents[members]]
    super_ids = torch.empty_like(parents)
    super_ids[roots] = torch.arange(roots.numel(), device=device, dtype=torch.long)
    nonroot_reps = torch.nonzero(kinds == 1, as_tuple=False).squeeze(1)
    super_ids[nonroot_reps] = super_ids[parents[nonroot_reps]]
    super_ids[members] = super_ids[parents[members]]
    root_leaf = leaf_ids[roots].clone()
    return leaf_ids, super_ids, root_leaf


class RRGS3QAT(nn.Module):
    ATTR_DIMS = {
        "xyz": 3, "scale": 3, "rotation": 3, "dc": 3,
        "sh1": 9, "sh2": 15, "sh3": 21,
    }

    def __init__(
        self, config, parents, kinds, quantizers, gs_mask, sh_mask,
        state_ids=None, leaf_ids=None, super_ids=None, root_leaf=None,
        leaf_mask=None, super_mask=None, scale_floor=None,
        xyz_normalizers=None, rep_xyz_scales=None, member_xyz_scales=None,
        xyz_coding="ecvq",
    ):
        super().__init__()
        self.config = config
        self.register_buffer("parents", parents.long())
        self.register_buffer("kinds", kinds.long())
        if state_ids is None:
            state_ids = torch.full_like(kinds, 2)  # reasonable representation
        self.register_buffer("state_ids", state_ids.long())
        if leaf_ids is None or super_ids is None or root_leaf is None:
            leaf_ids, super_ids, root_leaf = _derive_hierarchy_ids(
                parents.long(), kinds.long()
            )
        self.register_buffer("leaf_ids", leaf_ids.long())
        self.register_buffer("super_ids", super_ids.long())
        self.register_buffer("root_leaf", root_leaf.long())
        self.quantizers = nn.ModuleDict(quantizers)
        self.gs_mask = nn.Parameter(gs_mask.float())
        self.sh_mask = nn.Parameter(sh_mask.float())
        n_leaf = int(self.leaf_ids.max().item()) + 1
        n_super = int(self.super_ids.max().item()) + 1
        if leaf_mask is None:
            leaf_mask = torch.zeros(n_leaf, device=parents.device)
        if super_mask is None:
            super_mask = torch.zeros(n_super, device=parents.device)
        self.leaf_mask = nn.Parameter(leaf_mask.float())
        self.super_mask = nn.Parameter(super_mask.float())
        leaf_bad = torch.zeros(n_leaf, dtype=torch.int32, device=parents.device)
        leaf_bad.scatter_add_(
            0, self.leaf_ids, (self.state_ids <= 1).to(torch.int32)
        )
        leaf_eligible = leaf_bad == 0
        super_bad = torch.zeros(n_super, dtype=torch.int32, device=parents.device)
        super_bad.scatter_add_(
            0, self.super_ids,
            (~leaf_eligible[self.leaf_ids]).to(torch.int32),
        )
        super_eligible = super_bad == 0
        self.register_buffer("leaf_eligible", leaf_eligible)
        self.register_buffer("super_eligible", super_eligible)
        if scale_floor is None:
            floor = torch.zeros((), dtype=torch.float32, device=parents.device)
        else:
            floor = torch.as_tensor(
                scale_floor, dtype=torch.float32, device=parents.device
            ).reshape(())
        self.register_buffer("scale_floor", floor)
        if xyz_normalizers is None:
            xyz_normalizers = torch.empty(
                0, dtype=torch.float32, device=parents.device
            )
        else:
            xyz_normalizers = torch.as_tensor(
                xyz_normalizers, dtype=torch.float32, device=parents.device
            ).reshape(-1)
            if int(xyz_normalizers.numel()) != 2 or not bool(
                torch.isfinite(xyz_normalizers).all()
            ) or bool((xyz_normalizers <= 0).any()):
                raise ValueError("RRGS3 xyz_normalizers must contain two positive values")
        self.register_buffer("xyz_normalizers", xyz_normalizers)
        if xyz_coding not in ("ecvq", "fp16_residual_v1"):
            raise ValueError("invalid RRGS3 xyz coding mode")
        self.xyz_coding = xyz_coding
        for name, value, expected in (
            ("rep_xyz_scales", rep_xyz_scales, int(self.super_mask.numel())),
            ("member_xyz_scales", member_xyz_scales, int(self.leaf_mask.numel())),
        ):
            if value is None:
                value = torch.empty(0, dtype=torch.float32, device=parents.device)
            else:
                value = torch.as_tensor(
                    value, dtype=torch.float32, device=parents.device
                ).reshape(-1)
                if int(value.numel()) != expected or not bool(
                    torch.isfinite(value).all()
                ) or bool((value <= 0).any()):
                    raise ValueError("invalid RRGS3 {}".format(name))
            self.register_buffer(name, value)

    @property
    def uses_level_xyz_normalization(self):
        return int(self.xyz_normalizers.numel()) == 2

    @property
    def uses_group_xyz_normalization(self):
        return (
            int(self.rep_xyz_scales.numel()) == int(self.super_mask.numel())
            and int(self.member_xyz_scales.numel()) == int(self.leaf_mask.numel())
        )

    def _xyz_normalizer(self, prefix, reference):
        if not self.uses_level_xyz_normalization:
            return None
        index = 0 if prefix == "rep" else 1
        return self.xyz_normalizers[index].to(
            device=reference.device, dtype=reference.dtype
        )

    def _xyz_denominator(self, prefix, point_indices, reference):
        if self.uses_group_xyz_normalization:
            values = (
                self.rep_xyz_scales[self.super_ids[point_indices]]
                if prefix == "rep"
                else self.member_xyz_scales[self.leaf_ids[point_indices]]
            )
            return values.to(
                device=reference.device, dtype=reference.dtype
            ).unsqueeze(1)
        return self._xyz_normalizer(prefix, reference)

    def _ensure_scale_floor(self, xyz):
        current = float(self.scale_floor.reshape(()).item())
        if math.isfinite(current) and current > 0.0:
            return self.scale_floor.to(device=xyz.device, dtype=xyz.dtype)
        computed = scene_scale_floor(xyz)
        self.scale_floor.fill_(computed.detach().to(dtype=torch.float32))
        return computed.to(device=xyz.device, dtype=xyz.dtype)

    @staticmethod
    def _residual_inputs(
        xyz, log_scale, rotation, dc, rest, parents, kinds, scale_floor,
        xyz_normalizers=None, leaf_ids=None, super_ids=None,
        rep_xyz_scales=None, member_xyz_scales=None,
    ):
        """Build teacher-forced initialization residuals in RR coordinates."""
        rotation = _quat_normalize(rotation)
        flat_rest = rest.reshape(rest.shape[0], -1)
        result = {}
        for kind, prefix in ((1, "rep"), (2, "member")):
            idx = torch.nonzero(kinds == kind, as_tuple=False).squeeze(1)
            p = parents[idx]
            matrix = _quat_to_matrix(rotation[p])
            if rep_xyz_scales is not None and member_xyz_scales is not None:
                denom = (
                    rep_xyz_scales[super_ids[idx]]
                    if prefix == "rep" else member_xyz_scales[leaf_ids[idx]]
                ).unsqueeze(1)
            elif xyz_normalizers is not None:
                denom = xyz_normalizers[0 if prefix == "rep" else 1]
            else:
                denom = scale_denominator(log_scale[p], scale_floor)
            local = torch.bmm(
                (xyz[idx] - xyz[p]).unsqueeze(1), matrix
            ).squeeze(1) / denom
            relative = _quat_multiply(_quat_conjugate(rotation[p]), rotation[idx])
            result[prefix + "_xyz"] = clamp_fp16_values(local)
            result[prefix + "_scale"] = clamp_fp16_values(
                log_scale[idx] - log_scale[p]
            )
            result[prefix + "_rotation"] = clamp_fp16_values(_quat_log(relative))
            result[prefix + "_dc"] = clamp_fp16_values(dc[idx] - dc[p])
            for name, lo, hi in (("sh1", 0, 9), ("sh2", 9, 24), ("sh3", 24, 45)):
                result[prefix + "_" + name] = clamp_fp16_values(
                    flat_rest[idx, lo:hi] - flat_rest[p, lo:hi]
                )
        return result

    @classmethod
    @torch.no_grad()
    def initialize(
        cls, xyz, log_scale, rotation_raw, features_dc, features_rest,
        parents, kinds, config, state_ids=None,
    ):
        config.validate()
        dc = features_dc[:, 0, :]
        scale_floor = scene_scale_floor(xyz)
        leaf_ids, super_ids, root_leaf = _derive_hierarchy_ids(
            parents.long(), kinds.long()
        )
        rep_xyz_scales, member_xyz_scales = group_xyz_normalizers(
            xyz, rotation_raw, parents, kinds, leaf_ids, super_ids
        )
        inputs = cls._residual_inputs(
            xyz, log_scale, rotation_raw, dc, features_rest,
            parents, kinds, scale_floor, None, leaf_ids, super_ids,
            rep_xyz_scales, member_xyz_scales,
        )
        quantizers = {}
        for attr in cls.ATTR_DIMS:
            if attr == "xyz":
                continue
            key = "rep_" + attr
            size = (
                config.sh_codebook_size if attr.startswith("sh")
                else config.geometry_codebook_size
            )
            quantizers[key] = ECVQ.initialize(
                inputs[key], size, getattr(config, attr + "_lmbda"), config
            )

        # Initialize the member codebooks against the *decoded* representative
        # backbone. Teacher-forced member residuals hide representative error;
        # at the first hard forward that error is divided by a much smaller leaf
        # scale and causes a second-level collapse.
        rotation = _quat_normalize(rotation_raw)
        flat_rest = features_rest.reshape(features_rest.shape[0], -1)
        decoded_xyz = xyz.clone()
        decoded_scale = log_scale.clone()
        decoded_rotation = rotation.clone()
        decoded_dc = dc.clone()
        decoded_rest = flat_rest.clone()
        roots = torch.nonzero(kinds == 0, as_tuple=False).squeeze(1)
        decoded_dc[roots] = cls._fp16_ste(dc[roots], 1.0)
        decoded_rest[roots] = cls._fp16_ste(flat_rest[roots], 1.0)
        rep = torch.nonzero(kinds == 1, as_tuple=False).squeeze(1)
        parent = parents[rep]
        rep_q = {}
        rep_q["xyz"] = cls._fp16_ste(inputs["rep_xyz"], 1.0)
        for attr in cls.ATTR_DIMS:
            if attr != "xyz":
                rep_q[attr] = quantizers["rep_" + attr](
                    inputs["rep_" + attr], update_index=True,
                    rate_constrained=False, strength=1.0,
                )[0]
        matrix = _quat_to_matrix(decoded_rotation[parent])
        local = rep_q["xyz"] * rep_xyz_scales[
            super_ids[rep]
        ].unsqueeze(1)
        delta = torch.bmm(
            local.unsqueeze(1), matrix.transpose(1, 2)
        ).squeeze(1)
        decoded_xyz[rep] = decoded_xyz[parent] + delta
        decoded_scale[rep] = decoded_scale[parent] + rep_q["scale"]
        decoded_rotation[rep] = _quat_normalize(_quat_multiply(
            decoded_rotation[parent], _quat_exp(rep_q["rotation"])
        ))
        decoded_dc[rep] = decoded_dc[parent] + rep_q["dc"]
        decoded_rest[rep] = torch.cat((
            decoded_rest[parent, 0:9] + rep_q["sh1"],
            decoded_rest[parent, 9:24] + rep_q["sh2"],
            decoded_rest[parent, 24:45] + rep_q["sh3"],
        ), dim=1)

        member = torch.nonzero(kinds == 2, as_tuple=False).squeeze(1)
        parent = parents[member]
        matrix = _quat_to_matrix(decoded_rotation[parent])
        member_local = torch.bmm(
            (xyz[member] - decoded_xyz[parent]).unsqueeze(1), matrix
        ).squeeze(1)
        member_xyz_scales = torch.zeros(
            int(leaf_ids.max().item()) + 1,
            device=xyz.device, dtype=xyz.dtype,
        )
        member_xyz_scales.scatter_reduce_(
            0, leaf_ids[member], member_local.detach().abs().amax(dim=1),
            reduce="amax", include_self=True,
        )
        member_xyz_scales = member_xyz_scales.clamp_min(scale_floor).float()
        member_inputs = {
            "xyz": clamp_fp16_values(member_local / member_xyz_scales[
                leaf_ids[member]
            ].unsqueeze(1)),
            "scale": clamp_fp16_values(
                log_scale[member] - decoded_scale[parent]
            ),
            "rotation": clamp_fp16_values(_quat_log(_quat_multiply(
                _quat_conjugate(decoded_rotation[parent]), rotation[member]
            ))),
            "dc": clamp_fp16_values(dc[member] - decoded_dc[parent]),
            "sh1": clamp_fp16_values(
                flat_rest[member, 0:9] - decoded_rest[parent, 0:9]
            ),
            "sh2": clamp_fp16_values(
                flat_rest[member, 9:24] - decoded_rest[parent, 9:24]
            ),
            "sh3": clamp_fp16_values(
                flat_rest[member, 24:45] - decoded_rest[parent, 24:45]
            ),
        }
        for attr in cls.ATTR_DIMS:
            if attr == "xyz":
                continue
            key = "member_" + attr
            size = (
                config.sh_codebook_size if attr.startswith("sh")
                else config.geometry_codebook_size
            )
            quantizers[key] = ECVQ.initialize(
                member_inputs[attr], size,
                getattr(config, attr + "_lmbda"), config,
            )
        n = int(xyz.shape[0])
        # RDO initializes masks at logit zero (p=.5), hence all symbols are
        # initially retained at the 0.1 hard threshold.
        return cls(
            config, parents, kinds, quantizers,
            torch.zeros(n, device=xyz.device),
            torch.zeros(n, 3, device=xyz.device), state_ids=state_ids,
            leaf_ids=leaf_ids, super_ids=super_ids, root_leaf=root_leaf,
            scale_floor=scale_floor, rep_xyz_scales=rep_xyz_scales,
            member_xyz_scales=member_xyz_scales,
            xyz_coding="fp16_residual_v1",
        )

    @staticmethod
    def _fp16_ste(values, strength=1.0):
        safe = clamp_fp16_values(values)
        quantized = safe.to(torch.float16).to(values.dtype)
        return safe + float(strength) * (quantized - safe).detach()

    @staticmethod
    def _opacity_u8_ste(values, strength=1.0):
        lo = values.detach().amin()
        hi = values.detach().amax()
        step = (hi - lo).clamp_min(1e-8) / 255.0
        quantized = lo + torch.round((values - lo) / step).clamp(0, 255) * step
        return values + float(strength) * (quantized - values).detach(), lo, step

    def _quantize_attr(
        self, key, values, update_index, rate_constrained, strength,
    ):
        return self.quantizers[key](
            values, update_index, rate_constrained, strength=strength
        )

    def group_gates(self, masks_enabled=True):
        if not masks_enabled:
            leaf_soft = torch.ones_like(self.leaf_mask)
            super_soft = torch.ones_like(self.super_mask)
            point_soft = torch.ones_like(self.parents, dtype=torch.float32)
            return {
                "leaf_soft": leaf_soft, "leaf_gate": leaf_soft,
                "super_soft": super_soft, "super_gate": super_soft,
                "point_soft": point_soft, "point_gate": point_soft,
                "forced_leaf": torch.ones_like(self.leaf_mask, dtype=torch.bool),
                "forced_super": torch.ones_like(self.super_mask, dtype=torch.bool),
            }
        leaf_soft, leaf_gate = _hard_ste_mask(
            self.leaf_mask, self.config.mask_threshold
        )
        root_leaf_mask = torch.zeros_like(leaf_soft, dtype=torch.bool)
        root_leaf_mask[self.root_leaf] = True
        forced_leaf = root_leaf_mask | (~self.leaf_eligible)
        leaf_soft = torch.where(forced_leaf, torch.ones_like(leaf_soft), leaf_soft)
        leaf_gate = torch.where(forced_leaf, torch.ones_like(leaf_gate), leaf_gate)

        super_soft, super_gate = _hard_ste_mask(
            self.super_mask, self.config.mask_threshold
        )
        forced_super = ~self.super_eligible
        # Keep one deterministic anchor dependency tree even if every learned
        # gate crosses the hard threshold.
        anchor = int(torch.argmax(super_soft.detach()).item())
        forced_super = forced_super.clone()
        forced_super[anchor] = True
        super_soft = torch.where(
            forced_super, torch.ones_like(super_soft), super_soft
        )
        super_gate = torch.where(
            forced_super, torch.ones_like(super_gate), super_gate
        )
        point_soft = (
            leaf_soft[self.leaf_ids] * super_soft[self.super_ids]
        )
        point_gate = (
            leaf_gate[self.leaf_ids] * super_gate[self.super_ids]
        )
        return {
            "leaf_soft": leaf_soft, "leaf_gate": leaf_gate,
            "super_soft": super_soft, "super_gate": super_gate,
            "point_soft": point_soft, "point_gate": point_gate,
            "forced_leaf": forced_leaf, "forced_super": forced_super,
        }

    def validate_topology(self):
        n = int(self.parents.numel())
        if n == 0 or int(self.leaf_ids.numel()) != n or int(self.super_ids.numel()) != n:
            raise ValueError("invalid RRGS3 topology buffer lengths")
        n_leaf = int(self.leaf_mask.numel())
        n_super = int(self.super_mask.numel())
        representatives = self.kinds <= 1
        rep_counts = torch.zeros(n_leaf, dtype=torch.int32, device=self.parents.device)
        rep_counts.scatter_add_(0, self.leaf_ids, representatives.to(torch.int32))
        root_counts = torch.zeros(n_super, dtype=torch.int32, device=self.parents.device)
        root_counts.scatter_add_(0, self.super_ids, (self.kinds == 0).to(torch.int32))
        if bool((rep_counts != 1).any()) or bool((root_counts != 1).any()):
            raise ValueError("RRGS3 requires one representative per leaf and one root per supergroup")
        children = self.kinds != 0
        if bool((self.parents[children] < 0).any()):
            raise ValueError("RRGS3 child has no parent")
        child_idx = torch.nonzero(children, as_tuple=False).squeeze(1)
        parent = self.parents[child_idx]
        if bool((self.super_ids[parent] != self.super_ids[child_idx]).any()):
            raise ValueError("RRGS3 dependency crosses supergroups")
        member = self.kinds == 2
        member_idx = torch.nonzero(member, as_tuple=False).squeeze(1)
        if bool((self.leaf_ids[self.parents[member_idx]] != self.leaf_ids[member_idx]).any()):
            raise ValueError("RRGS3 member parent is outside its leaf")
        roots = torch.nonzero(self.kinds == 0, as_tuple=False).squeeze(1)
        expected_root_leaf = torch.empty(n_super, dtype=torch.long, device=self.parents.device)
        expected_root_leaf[self.super_ids[roots]] = self.leaf_ids[roots]
        if not torch.equal(expected_root_leaf, self.root_leaf):
            raise ValueError("RRGS3 root-leaf mapping is stale")
        return True

    def forward(
        self, xyz, log_scale, rotation_raw, features_dc, features_rest, opacity_raw,
        update_index=False, rate_constrained=False, estimate_rate=True,
        quantization_strength=1.0, masks_enabled=True,
    ):
        n = int(xyz.shape[0])
        if n != int(self.parents.shape[0]):
            raise ValueError("RRGS3 hierarchy size does not match Gaussian model")
        scale_floor = self._ensure_scale_floor(xyz)
        rotation = _quat_normalize(rotation_raw)
        dc = features_dc[:, 0, :]
        rest_flat = features_rest.reshape(n, -1)
        decoded_xyz = xyz
        decoded_scale = log_scale
        decoded_rotation = rotation
        decoded_dc = dc
        decoded_rest = rest_flat

        quantization_strength = min(1.0, max(0.0, float(quantization_strength)))
        if masks_enabled:
            individual_soft, individual_gate = _hard_ste_mask(
                self.gs_mask, self.config.mask_threshold
            )
            sh_soft, sh_gate = _hard_ste_mask(
                self.sh_mask, self.config.mask_threshold
            )
        else:
            individual_soft = torch.ones_like(self.gs_mask)
            individual_gate = torch.ones_like(self.gs_mask)
            sh_soft = torch.ones_like(self.sh_mask)
            sh_gate = torch.ones_like(self.sh_mask)
        backbone = self.kinds <= 1
        individual_soft = torch.where(
            backbone, torch.ones_like(individual_soft), individual_soft
        )
        individual_gate = torch.where(
            backbone, torch.ones_like(individual_gate), individual_gate
        )
        group = self.group_gates(masks_enabled=masks_enabled)
        gs_soft = individual_soft * group["point_soft"]
        gs_gate = individual_gate * group["point_gate"]
        expanded_sh = torch.cat((
            sh_gate[:, 0:1].expand(-1, 9),
            sh_gate[:, 1:2].expand(-1, 15),
            sh_gate[:, 2:3].expand(-1, 21),
        ), dim=1)

        roots = torch.nonzero(self.kinds == 0, as_tuple=False).squeeze(1)
        decoded_dc = decoded_dc.index_copy(
            0, roots, self._fp16_ste(dc[roots], quantization_strength)
        )
        decoded_rest = decoded_rest.index_copy(
            0, roots,
            self._fp16_ste(rest_flat[roots], quantization_strength)
            * expanded_sh[roots]
        )

        stream_bits = {}
        stream_vq_numerators = []
        stream_vq_counts = []
        stream_vq_losses = {}
        stream_index = {}
        direct_streams = {}

        for kind, prefix in ((1, "rep"), (2, "member")):
            idx = torch.nonzero(self.kinds == kind, as_tuple=False).squeeze(1)
            if not int(idx.numel()):
                continue
            p = self.parents[idx]
            matrix = _quat_to_matrix(decoded_rotation[p])
            denom = self._xyz_denominator(prefix, idx, xyz)
            if denom is None:
                denom = scale_denominator(decoded_scale[p], scale_floor)
            attr_values = {
                "xyz": clamp_fp16_values(torch.bmm(
                    (xyz[idx] - decoded_xyz[p]).unsqueeze(1), matrix
                ).squeeze(1) / denom),
                "scale": clamp_fp16_values(log_scale[idx] - decoded_scale[p]),
                "rotation": clamp_fp16_values(_quat_log(_quat_multiply(
                    _quat_conjugate(decoded_rotation[p]), rotation[idx]
                ))),
                "dc": clamp_fp16_values(dc[idx] - decoded_dc[p]),
                "sh1": clamp_fp16_values(
                    rest_flat[idx, 0:9] - decoded_rest[p, 0:9]
                ),
                "sh2": clamp_fp16_values(
                    rest_flat[idx, 9:24] - decoded_rest[p, 9:24]
                ),
                "sh3": clamp_fp16_values(
                    rest_flat[idx, 24:45] - decoded_rest[p, 24:45]
                ),
            }
            q = {}
            for attr, values in attr_values.items():
                key = prefix + "_" + attr
                if attr == "xyz" and self.xyz_coding == "fp16_residual_v1":
                    q[attr] = self._fp16_ste(values, quantization_strength)
                    error = (q[attr].detach() - values.detach()).square().mean()
                    stream_vq_losses[key] = error
                    bits = values.new_full((len(values),), 48.0)
                    weight = gs_soft[idx]
                    stream_bits[key] = (
                        (bits * weight).sum()
                        if estimate_rate else bits.sum() * 0.0
                    )
                    direct_streams[key] = q[attr]
                    continue
                (
                    q[attr], bits, vq_loss, index,
                    vq_numerator, vq_count,
                ) = self._quantize_attr(
                    key, values, update_index, rate_constrained,
                    quantization_strength,
                )
                weight = gs_soft[idx]
                if attr.startswith("sh"):
                    weight = weight * sh_soft[idx, int(attr[-1]) - 1]
                stream_bits[key] = (bits * weight).sum() if estimate_rate else bits.sum() * 0.0
                stream_vq_numerators.append(vq_numerator)
                stream_vq_counts.append(vq_count)
                stream_vq_losses[key] = vq_loss
                stream_index[key] = index

            local = q["xyz"] * denom
            delta = torch.bmm(local.unsqueeze(1), matrix.transpose(1, 2)).squeeze(1)
            decoded_xyz = decoded_xyz.index_copy(0, idx, decoded_xyz[p] + delta)
            decoded_scale = decoded_scale.index_copy(0, idx, decoded_scale[p] + q["scale"])
            decoded_rotation = decoded_rotation.index_copy(0, idx, _quat_normalize(
                _quat_multiply(decoded_rotation[p], _quat_exp(q["rotation"]))
            ))
            decoded_dc = decoded_dc.index_copy(0, idx, decoded_dc[p] + q["dc"])
            child_rest = torch.cat((
                decoded_rest[p, 0:9] + q["sh1"],
                decoded_rest[p, 9:24] + q["sh2"],
                decoded_rest[p, 24:45] + q["sh3"],
            ), dim=1) * expanded_sh[idx]
            decoded_rest = decoded_rest.index_copy(0, idx, child_rest)

        opacity_q, opacity_min, opacity_step = self._opacity_u8_ste(
            opacity_raw, quantization_strength
        )
        opacity_levels = torch.round((opacity_raw - opacity_min) / opacity_step).clamp(0, 255).long()
        opacity_counts = torch.bincount(opacity_levels.detach().reshape(-1), minlength=256).float() + 1.0
        opacity_symbol_bits = -torch.log2(opacity_counts / opacity_counts.sum()).to(opacity_raw.device)
        opacity_bits = (opacity_symbol_bits[opacity_levels].reshape(-1) * gs_soft).sum()
        stream_bits["opacity"] = opacity_bits if estimate_rate else opacity_bits * 0.0

        # SH masks apply after prediction/VQ so that turning a block back on is
        # always possible during training.
        # True fixed cost that survives codebook shrink: roots plus learned VQ
        # tables and a compact hierarchy.  Assignment entropy remains fully
        # differentiable through learned categorical logits.
        # Matches the codec payload exactly: xyz/log-scale/quaternion are
        # FP32, while DC and the 45 non-DC SH coefficients are FP16. Opacity
        # is accounted by its own categorical stream below.
        root_bits_per_node = (3 + 3 + 4) * 32 + (3 + 45) * 16
        root_bits = group["point_soft"][roots].sum() * root_bits_per_node
        table_bits = sum(q.codebook.numel() * 16 + q.logits.numel() * 16 for q in self.quantizers.values())
        hierarchy_bits = (
            group["point_soft"].sum() * 2.0
            + group["point_soft"][backbone].sum() * 8.0
        )
        stream_bits["root_raw"] = root_bits if estimate_rate else root_bits * 0.0
        stream_bits["hierarchy"] = hierarchy_bits if estimate_rate else hierarchy_bits * 0.0
        constant_bits = xyz.new_tensor(float(table_bits))
        total_bits = sum(stream_bits.values()) + constant_bits
        total_dims = sum(self.ATTR_DIMS.values()) * 2 + 1
        rate_loss = sum(
            stream_bits[key] / self.quantizers[key].lmbda
            for key in self.quantizers
        ) / float(max(n * total_dims, 1))
        if self.xyz_coding == "fp16_residual_v1":
            rate_loss = rate_loss + sum(
                stream_bits[prefix + "_xyz"] / self.config.xyz_lmbda
                for prefix in ("rep", "member")
            ) / float(max(n * total_dims, 1))
        rate_loss = rate_loss + stream_bits["opacity"] / float(max(n * 256, 1))
        rate_loss = rate_loss + (
            stream_bits["root_raw"] + stream_bits["hierarchy"]
        ) / float(max(n * total_dims * 256, 1))
        vq_count = sum(stream_vq_counts)
        vq_loss = sum(stream_vq_numerators) / float(max(vq_count, 1))

        # Four-state weights: underrepresented=0, misallocated=1,
        # reasonable=.5, redundant=2.  The dependency backbone remains kept.
        state_weights = xyz.new_tensor((0.0, 1.0, 0.5, 2.0))[self.state_ids.clamp(0, 3)]
        if masks_enabled:
            gs_mask_loss = (gs_soft * state_weights).mean()
            sh_mask_loss = (sh_soft * state_weights.unsqueeze(1)).mean()
            group_mask_loss = (
                group["point_soft"] * state_weights
            ).mean()
        else:
            gs_mask_loss = xyz.sum() * 0.0
            sh_mask_loss = xyz.sum() * 0.0
            group_mask_loss = xyz.sum() * 0.0
        effective = gs_gate.detach().sum()
        xyz_world_rmse = (decoded_xyz - xyz).square().mean().sqrt()
        return {
            "proxy": {
                "xyz": decoded_xyz,
                "scaling": torch.exp(decoded_scale) * gs_gate.unsqueeze(1),
                "log_scale": decoded_scale,
                "rotation": decoded_rotation,
                "features_dc": decoded_dc.unsqueeze(1),
                "features_rest": decoded_rest.reshape_as(features_rest),
                "opacity_raw": opacity_q,
                "opacity_gate": gs_gate.unsqueeze(1),
            },
            "bits": total_bits,
            "bits_per_gaussian": total_bits / float(max(n, 1)),
            "rate_loss": rate_loss,
            "vq_loss": vq_loss,
            "vq_stream_losses": stream_vq_losses,
            "xyz_world_rmse": xyz_world_rmse,
            "gs_mask_loss": gs_mask_loss,
            "sh_mask_loss": sh_mask_loss,
            "group_mask_loss": group_mask_loss,
            "effective_gaussians": effective,
            "pruned_fraction": 1.0 - effective / float(max(n, 1)),
            "sh_active_fraction": sh_gate.detach().mean(),
            "active_leaf_groups": group["leaf_gate"].detach().sum(),
            "active_supergroups": group["super_gate"].detach().sum(),
            "group_pruned_gaussians": (
                1.0 - group["point_gate"].detach()
            ).sum(),
            "constant_bits": constant_bits,
            "streams": stream_bits,
            "indices": stream_index,
            "direct_streams": direct_streams,
            "opacity_min": opacity_min,
            "opacity_step": opacity_step,
        }

    @torch.no_grad()
    def topology_snapshot(self):
        return {
            "parents": self.parents.clone(),
            "kinds": self.kinds.clone(),
            "root_leaf": self.root_leaf.clone(),
            "caches": {
                key: quantizer.index_cache.clone()
                for key, quantizer in self.quantizers.items()
            },
        }

    @torch.no_grad()
    def restore_topology(self, snapshot):
        self.parents.copy_(snapshot["parents"])
        self.kinds.copy_(snapshot["kinds"])
        self.root_leaf.copy_(snapshot["root_leaf"])
        for key, cache in snapshot["caches"].items():
            self.quantizers[key].index_cache = cache.clone()
        self.validate_topology()

    def _current_leaf_representatives(self):
        n_leaf = int(self.leaf_mask.numel())
        result = torch.empty(n_leaf, dtype=torch.long, device=self.parents.device)
        reps = torch.nonzero(self.kinds <= 1, as_tuple=False).squeeze(1)
        result[self.leaf_ids[reps]] = reps
        return result

    def _current_roots(self):
        n_super = int(self.super_mask.numel())
        result = torch.empty(n_super, dtype=torch.long, device=self.parents.device)
        roots = torch.nonzero(self.kinds == 0, as_tuple=False).squeeze(1)
        result[self.super_ids[roots]] = roots
        return result

    @staticmethod
    def _median_candidate(values, point_indices):
        if int(point_indices.numel()) == 1:
            return point_indices[0]
        block = values[point_indices].float()
        scale = block.std(dim=0, unbiased=False).clamp_min(1e-6)
        center = block.median(dim=0).values
        score = ((block - center) / scale).square().mean(dim=1)
        best = score.min()
        tied = point_indices[score == best]
        return tied.min()

    def _candidate_table(
        self, xyz, log_scale, rotation, dc, rest, active_points, leaf_reps,
    ):
        n_leaf = int(self.leaf_mask.numel())
        table = leaf_reps[:, None].repeat(1, 4)
        order = torch.argsort(self.leaf_ids)
        counts = torch.bincount(
            self.leaf_ids, minlength=n_leaf
        ).detach().cpu().tolist()
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + int(count))
        rotation = _quat_normalize(rotation)
        geometry = torch.cat((log_scale, rotation), dim=1)
        appearance = torch.cat((dc, rest.reshape(rest.shape[0], -1)), dim=1)
        for leaf in range(n_leaf):
            points = order[offsets[leaf]:offsets[leaf + 1]]
            eligible = points[active_points[points]]
            current = leaf_reps[leaf]
            if not bool((eligible == current).any()):
                eligible = torch.cat((current.reshape(1), eligible))
            table[leaf, 1] = self._median_candidate(xyz, eligible)
            table[leaf, 2] = self._median_candidate(geometry, eligible)
            table[leaf, 3] = self._median_candidate(appearance, eligible)
        return table

    def _pair_residuals(
        self, prefix, xyz, log_scale, rotation, dc, rest,
        child, parent, sh_hard,
    ):
        parent_rotation = rotation[parent]
        matrix = _quat_to_matrix(parent_rotation)
        denom = self._xyz_denominator(prefix, child, xyz)
        if denom is None:
            denom = scale_denominator(
                log_scale[parent], self._ensure_scale_floor(xyz)
            )
        parent_rest = rest.reshape(rest.shape[0], -1)[parent].clone()
        expanded = torch.cat((
            sh_hard[parent, 0:1].expand(-1, 9),
            sh_hard[parent, 1:2].expand(-1, 15),
            sh_hard[parent, 2:3].expand(-1, 21),
        ), dim=1)
        parent_rest *= expanded
        child_rest = rest.reshape(rest.shape[0], -1)[child]
        return {
            "xyz": clamp_fp16_values(torch.bmm(
                (xyz[child] - xyz[parent]).unsqueeze(1), matrix
            ).squeeze(1) / denom),
            "scale": clamp_fp16_values(log_scale[child] - log_scale[parent]),
            "rotation": clamp_fp16_values(_quat_log(_quat_multiply(
                _quat_conjugate(parent_rotation), rotation[child]
            ))),
            "dc": clamp_fp16_values(dc[child] - dc[parent]),
            "sh1": clamp_fp16_values(child_rest[:, 0:9] - parent_rest[:, 0:9]),
            "sh2": clamp_fp16_values(child_rest[:, 9:24] - parent_rest[:, 9:24]),
            "sh3": clamp_fp16_values(child_rest[:, 24:45] - parent_rest[:, 24:45]),
        }

    def _score_pairs(
        self, prefix, values, child, group_index, n_groups,
        sh_hard, rate_constrained,
    ):
        score = values["xyz"].new_zeros(n_groups)
        for attr, residual in values.items():
            active = torch.ones(len(child), dtype=torch.bool, device=child.device)
            if attr.startswith("sh"):
                active = sh_hard[child, int(attr[-1]) - 1]
            if not bool(active.any()):
                continue
            key = prefix + "_" + attr
            if attr == "xyz" and self.xyz_coding == "fp16_residual_v1":
                quantized = residual[active].to(torch.float16).to(residual.dtype)
                cost = torch.linalg.vector_norm(
                    residual[active] - quantized, dim=1
                )
            else:
                cost = self.quantizers[key].assignment_cost(
                    residual[active], rate_constrained
                )
            score.scatter_add_(0, group_index[active], cost)
        return score

    def _score_leaf_candidates(
        self, candidates, xyz, log_scale, rotation, dc, rest,
        active_points, active_leaf, roots, rate_constrained,
    ):
        n_leaf, slots = candidates.shape
        point_index = torch.arange(len(self.parents), device=self.parents.device)
        sh_hard = torch.sigmoid(self.sh_mask) > self.config.mask_threshold
        scores = xyz.new_full((n_leaf, slots), float("inf"))
        for slot in range(slots):
            candidate = candidates[:, slot]
            valid_leaf = active_leaf.clone()
            if slot:
                valid_leaf &= (
                    candidate[:, None] != candidates[:, :slot]
                ).all(dim=1)
            member_mask = (
                active_points & valid_leaf[self.leaf_ids]
                & (point_index != candidate[self.leaf_ids])
            )
            member = torch.nonzero(member_mask, as_tuple=False).squeeze(1)
            score = xyz.new_zeros(n_leaf)
            if int(member.numel()):
                parent = candidate[self.leaf_ids[member]]
                values = self._pair_residuals(
                    "member", xyz, log_scale, rotation, dc, rest,
                    member, parent, sh_hard,
                )
                score += self._score_pairs(
                    "member", values, member, self.leaf_ids[member],
                    n_leaf, sh_hard, rate_constrained,
                )
            leaf_index = torch.arange(n_leaf, device=xyz.device)
            nonroot = valid_leaf & (leaf_index != self.root_leaf[self.super_ids[candidate]])
            rep = candidate[nonroot]
            if int(rep.numel()):
                parent = roots[self.super_ids[rep]]
                values = self._pair_residuals(
                    "rep", xyz, log_scale, rotation, dc, rest,
                    rep, parent, sh_hard,
                )
                score += self._score_pairs(
                    "rep", values, rep, self.leaf_ids[rep],
                    n_leaf, sh_hard, rate_constrained,
                )
            scores[valid_leaf, slot] = score[valid_leaf]
        return scores

    def _select_leaf_representatives(
        self, xyz, log_scale, rotation, dc, rest, active_points,
        active_leaf, roots, margin, rate_constrained,
    ):
        current = self._current_leaf_representatives()
        candidates = self._candidate_table(
            xyz, log_scale, rotation, dc, rest, active_points, current
        )
        scores = self._score_leaf_candidates(
            candidates, xyz, log_scale, rotation, dc, rest,
            active_points, active_leaf, roots, rate_constrained,
        )
        best_score, best_slot = scores.min(dim=1)
        current_score = scores[:, 0]
        accept = active_leaf & torch.isfinite(best_score) & (
            best_score <= current_score * (1.0 - margin)
        )
        selected = current.clone()
        selected[accept] = candidates[accept, best_slot[accept]]
        return selected, int((selected != current).sum().item()), float(
            (current_score[accept] - best_score[accept]).sum().item()
        )

    def _select_roots(
        self, leaf_reps, xyz, log_scale, rotation, dc, rest,
        active_leaf, active_super, margin, rate_constrained,
    ):
        # If the representative of the current root leaf changed in the leaf
        # pass, that new representative is the mandatory baseline root.
        current = leaf_reps[self.root_leaf]
        n_super = int(self.super_mask.numel())
        leaves_per_super = torch.bincount(
            self.super_ids[leaf_reps], minlength=n_super
        )
        slots = int(leaves_per_super.max().item())
        candidates = current[:, None].repeat(1, max(slots, 1))
        for super_id in range(n_super):
            reps = leaf_reps[
                (self.super_ids[leaf_reps] == super_id) & active_leaf
            ]
            reps = reps[reps != current[super_id]]
            amount = min(int(reps.numel()), candidates.shape[1] - 1)
            if amount:
                candidates[super_id, 1:1 + amount] = reps[:amount]
        sh_hard = torch.sigmoid(self.sh_mask) > self.config.mask_threshold
        scores = xyz.new_full(candidates.shape, float("inf"))
        for slot in range(candidates.shape[1]):
            root = candidates[:, slot]
            valid_super = active_super.clone()
            if slot:
                valid_super &= (
                    root[:, None] != candidates[:, :slot]
                ).all(dim=1)
            active_rep = active_leaf & valid_super[self.super_ids[leaf_reps]]
            rep = leaf_reps[active_rep]
            rep = rep[rep != root[self.super_ids[rep]]]
            score = xyz.new_zeros(n_super)
            if int(rep.numel()):
                parent = root[self.super_ids[rep]]
                values = self._pair_residuals(
                    "rep", xyz, log_scale, rotation, dc, rest,
                    rep, parent, sh_hard,
                )
                score += self._score_pairs(
                    "rep", values, rep, self.super_ids[rep],
                    n_super, sh_hard, rate_constrained,
                )
            scores[valid_super, slot] = score[valid_super]
        best_score, best_slot = scores.min(dim=1)
        current_score = scores[:, 0]
        accept = active_super & torch.isfinite(best_score) & (
            best_score <= current_score * (1.0 - margin)
        )
        selected = current.clone()
        selected[accept] = candidates[accept, best_slot[accept]]
        return selected, int((selected != current).sum().item()), float(
            (current_score[accept] - best_score[accept]).sum().item()
        )

    @torch.no_grad()
    def _install_topology(self, leaf_reps, roots):
        self.kinds.fill_(2)
        self.kinds[leaf_reps] = 1
        self.kinds[roots] = 0
        self.parents.fill_(-1)
        root_for_point = roots[self.super_ids]
        self.parents[leaf_reps] = root_for_point[leaf_reps]
        self.parents[roots] = -1
        members = self.kinds == 2
        self.parents[members] = leaf_reps[self.leaf_ids[members]]
        self.root_leaf.copy_(self.leaf_ids[roots])
        self.validate_topology()

    @torch.no_grad()
    def reselect_representatives(
        self, xyz, log_scale, rotation_raw, features_dc, features_rest,
        margin=0.01, rate_constrained=False,
    ):
        """Two-pass deterministic hard topology refresh under current ECVQ."""
        snapshot = self.topology_snapshot()
        rotation = _quat_normalize(rotation_raw)
        dc = features_dc[:, 0, :]
        group = self.group_gates()
        active_leaf = group["leaf_gate"].detach() > 0.5
        active_super = group["super_gate"].detach() > 0.5
        # Use the learned individual gate here, not the old topology's forced
        # backbone gate. If an old representative is demoted, it should only
        # be scored as a member when its own keep gate is active. The current
        # representative remains a valid candidate independently below.
        raw_point = torch.sigmoid(self.gs_mask) > self.config.mask_threshold
        active_points = (
            raw_point & active_leaf[self.leaf_ids]
            & active_super[self.super_ids]
        )
        improvement = 0.0
        for _ in range(2):
            roots = self._current_roots()
            leaf_reps, leaf_swaps, leaf_gain = self._select_leaf_representatives(
                xyz, log_scale, rotation, dc, features_rest,
                active_points, active_leaf, roots, margin, rate_constrained,
            )
            roots, root_swaps, root_gain = self._select_roots(
                leaf_reps, xyz, log_scale, rotation, dc, features_rest,
                active_leaf, active_super, margin, rate_constrained,
            )
            self._install_topology(leaf_reps, roots)
            improvement += leaf_gain + root_gain
        for quantizer in self.quantizers.values():
            quantizer.index_cache = torch.empty(
                0, dtype=torch.long, device=self.parents.device
            )
        old_leaf_reps = torch.empty_like(self._current_leaf_representatives())
        old_rep = torch.nonzero(snapshot["kinds"] <= 1, as_tuple=False).squeeze(1)
        old_leaf_reps[self.leaf_ids[old_rep]] = old_rep
        old_roots = torch.empty_like(self._current_roots())
        old_root = torch.nonzero(snapshot["kinds"] == 0, as_tuple=False).squeeze(1)
        old_roots[self.super_ids[old_root]] = old_root
        leaf_swaps = int((self._current_leaf_representatives() != old_leaf_reps).sum().item())
        root_swaps = int((self._current_roots() != old_roots).sum().item())
        return {
            "snapshot": snapshot,
            "leaf_swaps": leaf_swaps,
            "root_swaps": root_swaps,
            "rdo_improvement": improvement,
        }

    @torch.no_grad()
    def reactivate_codewords(self, probability_threshold=1e-5):
        return {
            key: quantizer.reactivate_codewords(probability_threshold)
            for key, quantizer in self.quantizers.items()
        }

    def parameter_groups(
        self, codebook_lr, logits_lr, gs_mask_lr, sh_mask_lr, group_mask_lr,
    ):
        return [
            {"params": [q.codebook for q in self.quantizers.values()], "lr": codebook_lr, "name": "rr_v3_codebook"},
            {"params": [q.logits for q in self.quantizers.values()], "lr": logits_lr, "name": "rr_v3_logits"},
            {"params": [self.gs_mask], "lr": gs_mask_lr, "name": "rr_v3_gs_mask"},
            {"params": [self.sh_mask], "lr": sh_mask_lr, "name": "rr_v3_sh_mask"},
            {"params": [self.leaf_mask, self.super_mask], "lr": group_mask_lr, "name": "rr_v3_group_mask"},
        ]

    def export_state(self):
        return {
            "format": "rrgs3",
            "config": self.config.as_dict(),
            "parents": self.parents.detach().cpu(),
            "kinds": self.kinds.detach().cpu(),
            "state_ids": self.state_ids.detach().cpu(),
            "leaf_ids": self.leaf_ids.detach().cpu(),
            "super_ids": self.super_ids.detach().cpu(),
            "root_leaf": self.root_leaf.detach().cpu(),
            "gs_mask": self.gs_mask.detach().cpu(),
            "sh_mask": self.sh_mask.detach().cpu(),
            "leaf_mask": self.leaf_mask.detach().cpu(),
            "super_mask": self.super_mask.detach().cpu(),
            "scale_floor": self.scale_floor.detach().cpu(),
            "xyz_normalization": (
                "group_max_abs_v1" if self.uses_group_xyz_normalization
                else (
                    "level_max_abs_v1" if self.uses_level_xyz_normalization
                    else "parent_scale_legacy"
                )
            ),
            "xyz_coding": self.xyz_coding,
            "xyz_normalizers": self.xyz_normalizers.detach().cpu(),
            "rep_xyz_scales": self.rep_xyz_scales.detach().cpu(),
            "member_xyz_scales": self.member_xyz_scales.detach().cpu(),
            "quantizers": {
                key: value.export_state() for key, value in self.quantizers.items()
            },
        }

    @classmethod
    def from_state(cls, state, device):
        config = RRGS3Config(**state["config"])
        quantizers = {
            key: ECVQ.from_state(value, device)
            for key, value in state["quantizers"].items()
        }
        return cls(
            config, state["parents"].to(device), state["kinds"].to(device),
            quantizers, state["gs_mask"].to(device), state["sh_mask"].to(device),
            state.get("state_ids", None).to(device)
            if state.get("state_ids", None) is not None else None,
            state.get("leaf_ids", None).to(device)
            if state.get("leaf_ids", None) is not None else None,
            state.get("super_ids", None).to(device)
            if state.get("super_ids", None) is not None else None,
            state.get("root_leaf", None).to(device)
            if state.get("root_leaf", None) is not None else None,
            state.get("leaf_mask", None).to(device)
            if state.get("leaf_mask", None) is not None else None,
            state.get("super_mask", None).to(device)
            if state.get("super_mask", None) is not None else None,
            scale_floor=state.get("scale_floor", None),
            xyz_normalizers=(
                state.get("xyz_normalizers", None)
                if state.get("xyz_normalization") == "level_max_abs_v1"
                else None
            ),
            rep_xyz_scales=(
                state.get("rep_xyz_scales", None)
                if state.get("xyz_normalization") == "group_max_abs_v1"
                else None
            ),
            member_xyz_scales=(
                state.get("member_xyz_scales", None)
                if state.get("xyz_normalization") == "group_max_abs_v1"
                else None
            ),
            xyz_coding=state.get(
                "xyz_coding",
                "ecvq" if "rep_xyz" in quantizers else "fp16_residual_v1",
            ),
        )
