"""Quantization-aware Representative--Residual training utilities.

The forward pass exactly mirrors the geometry transforms in ``rr_codec`` and
uses straight-through rounding.  A differentiable factorized Laplace model
provides a rate proxy; final model selection still uses actual bitstream bytes.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class RRQATConfig:
    xyz_absolute_bits: int = 20
    xyz_residual_step: float = 2.0 ** -14
    scale_step: float = 1e-4
    rotation_step: float = 1e-5
    opacity_step: float = 1e-4
    feature_step: float = 1e-4
    header_bytes: int = 2048
    rate_sample_size: int = 65536

    @classmethod
    def from_args(cls, args):
        return cls(
            xyz_absolute_bits=args.rr_xyz_absolute_bits,
            xyz_residual_step=args.rr_xyz_residual_step,
            scale_step=args.rr_scale_step,
            rotation_step=args.rr_rotation_step,
            opacity_step=args.rr_opacity_step,
            feature_step=args.rr_feature_step,
            header_bytes=args.rr_rate_header_bytes,
            rate_sample_size=args.rr_rate_sample_size,
        )

    def validate(self):
        if self.xyz_absolute_bits < 2 or self.xyz_absolute_bits > 30:
            raise ValueError("rr_xyz_absolute_bits must be in [2, 30]")
        for name in (
            "xyz_residual_step", "scale_step", "rotation_step",
            "opacity_step", "feature_step",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError("{} must be positive and finite".format(name))
        if self.rate_sample_size < 1:
            raise ValueError("rr_rate_sample_size must be positive")

    def as_dict(self):
        return {
            "xyz_absolute_bits": self.xyz_absolute_bits,
            "xyz_residual_step": self.xyz_residual_step,
            "scale_step": self.scale_step,
            "rotation_step": self.rotation_step,
            "opacity_step": self.opacity_step,
            "feature_step": self.feature_step,
        }


def ste_quantize(values, step):
    quantized = torch.round(values / step) * step
    return values + (quantized - values).detach()


def _quat_normalize(q):
    result = torch.nn.functional.normalize(q, dim=-1, eps=1e-12)
    sign = torch.where(result[..., :1] < 0, -torch.ones_like(result[..., :1]), torch.ones_like(result[..., :1]))
    return result * sign


def _quat_conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def _quat_multiply(left, right):
    w1, x1, y1, z1 = left.unbind(-1)
    w2, x2, y2, z2 = right.unbind(-1)
    return torch.stack((
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ), dim=-1)


def _quat_to_matrix(q):
    q = _quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def _quat_log(q):
    q = _quat_normalize(q)
    vector = q[..., 1:]
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(norm, torch.clamp(q[..., :1], min=1e-12))
    safe_norm = norm.clamp_min(1e-8)
    scale = torch.where(
        norm > 1e-8, angle / safe_norm, 2.0 * torch.ones_like(norm)
    )
    return vector * scale


def _quat_exp(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    half = 0.5 * angle
    safe_angle = angle.clamp_min(1e-8)
    scale = torch.where(
        angle > 1e-8,
        torch.sin(half) / safe_angle,
        0.5 * torch.ones_like(angle),
    )
    return _quat_normalize(torch.cat((torch.cos(half), vector * scale), dim=-1))


def _laplace_cdf(value, scale):
    # torch.where evaluates both branches.  Clamp each exponent to its valid
    # half-line so an unselected branch cannot overflow and poison gradients.
    negative_exponent = torch.clamp(value / scale, max=0.0)
    positive_exponent = torch.clamp(-value / scale, max=0.0)
    return torch.where(
        value < 0,
        0.5 * torch.exp(negative_exponent),
        1.0 - 0.5 * torch.exp(positive_exponent),
    )


def _rate_stats(reference, n, stream_names, constant_bits=0.0):
    streams = {name: reference.new_zeros(()) for name in stream_names}
    constant = reference.new_tensor(float(constant_bits))
    total = sum(streams.values()) + constant
    geometry_names = [name for name in stream_names if any(
        token in name for token in ("xyz", "scale", "rotation")
    )]
    appearance_names = [name for name in stream_names if name not in geometry_names]
    return {
        "bits": total,
        "bits_per_gaussian": total / float(n),
        "geometry_bits": sum(streams[name] for name in geometry_names),
        "appearance_bits": sum(streams[name] for name in appearance_names),
        "constant_bits": constant,
        "streams": streams,
    }


def entropy_bits(values, step, center=None):
    """Differentiable discrete-Laplace cross entropy for one symbol stream."""
    if values.numel() == 0:
        return values.sum()
    flattened = values.reshape(values.shape[0], -1)
    if center is None:
        center = flattened.detach().median(dim=0, keepdim=True).values
    elif not torch.is_tensor(center):
        center = torch.as_tensor(center, device=values.device, dtype=values.dtype)
    centered = flattened - center
    scale = centered.detach().abs().mean(dim=0, keepdim=True).clamp_min(float(step) * 0.5)
    upper = _laplace_cdf(centered + 0.5 * float(step), scale)
    lower = _laplace_cdf(centered - 0.5 * float(step), scale)
    probability = (upper - lower).clamp_min(2.0 ** -24)
    return (-torch.log2(probability)).sum()


def sampled_entropy_bits(values, step, max_rows, center=None):
    """Unbiased row-sampled rate estimate that bounds QAT memory use."""
    rows = int(values.shape[0])
    if rows <= max_rows:
        return entropy_bits(values, step, center=center)
    indices = torch.randint(rows, (max_rows,), device=values.device)
    return entropy_bits(values[indices], step, center=center) * (float(rows) / float(max_rows))


def _representative_indices(group_id, is_representative):
    n_groups = int(group_id.max().item()) + 1
    representative_indices = torch.nonzero(is_representative, as_tuple=False).squeeze(1)
    if int(representative_indices.numel()) != n_groups:
        raise ValueError("RR layout must contain exactly one representative per group")
    order = torch.argsort(group_id[representative_indices])
    representative_indices = representative_indices[order]
    expected = torch.arange(n_groups, device=group_id.device, dtype=group_id.dtype)
    if not torch.equal(group_id[representative_indices], expected):
        raise ValueError("RR group ids must be contiguous from zero")
    return representative_indices


def build_rr_qat_proxy(
    xyz, log_scale, rotation_raw, features_dc, features_rest, opacity_raw,
    group_id, is_representative, config, estimate_rate=True,
):
    """Return an STE proxy and optionally build the differentiable rate graph."""
    config.validate()
    n = int(xyz.shape[0])
    if n == 0:
        raise ValueError("cannot quantize an empty Gaussian model")
    representative_indices = _representative_indices(group_id, is_representative)
    representative_for_point = representative_indices[group_id]
    member_mask = ~is_representative
    member_indices = torch.nonzero(member_mask, as_tuple=False).squeeze(1)

    rotation = _quat_normalize(rotation_raw)
    bbox_min = xyz.detach().amin(dim=0)
    bbox_max = xyz.detach().amax(dim=0)
    scene_extent = (bbox_max - bbox_min).max().clamp_min(1e-8)
    xyz_absolute_step = scene_extent / float((1 << config.xyz_absolute_bits) - 1)
    local_scale_floor = scene_extent / float(1 << 16)

    rep_xyz_raw = xyz[representative_indices]
    rep_scale_raw = log_scale[representative_indices]
    rep_rotation_raw = rotation[representative_indices]
    rep_xyz_q = bbox_min + ste_quantize(rep_xyz_raw - bbox_min, xyz_absolute_step)
    rep_scale_q = ste_quantize(rep_scale_raw, config.scale_step)
    rep_rotation_q = _quat_normalize(ste_quantize(rep_rotation_raw, config.rotation_step))

    xyz_q = rep_xyz_q[group_id]
    scale_q = rep_scale_q[group_id]
    rotation_q = rep_rotation_q[group_id]
    xyz_residual = xyz.new_empty((0, 3))
    scale_residual = log_scale.new_empty((0, 3))
    rotation_residual = rotation.new_empty((0, 3))
    if int(member_indices.numel()):
        rep_for_member = representative_for_point[member_indices]
        encoding_matrix = _quat_to_matrix(rotation[rep_for_member])
        delta = xyz[member_indices] - xyz[rep_for_member]
        xyz_residual = torch.bmm(delta.unsqueeze(1), encoding_matrix).squeeze(1)
        denominator = torch.maximum(
            torch.exp(log_scale[rep_for_member]),
            local_scale_floor.expand_as(log_scale[rep_for_member]),
        )
        xyz_residual = xyz_residual / denominator
        xyz_residual_q = ste_quantize(xyz_residual, config.xyz_residual_step)

        group_for_member = group_id[member_indices]
        decoded_denominator = torch.maximum(
            torch.exp(rep_scale_q[group_for_member]),
            local_scale_floor.expand_as(rep_scale_q[group_for_member]),
        )
        local = xyz_residual_q * decoded_denominator
        decoding_matrix = _quat_to_matrix(rep_rotation_q[group_for_member])
        decoded_delta = torch.bmm(
            local.unsqueeze(1), decoding_matrix.transpose(1, 2)
        ).squeeze(1)
        xyz_q = xyz_q.index_copy(0, member_indices, decoded_delta + rep_xyz_q[group_for_member])

        scale_residual = log_scale[member_indices] - log_scale[rep_for_member]
        scale_residual_q = ste_quantize(scale_residual, config.scale_step)
        scale_q = scale_q.index_copy(
            0, member_indices, scale_residual_q + rep_scale_q[group_for_member]
        )

        relative_q = _quat_multiply(
            _quat_conjugate(rotation[rep_for_member]), rotation[member_indices]
        )
        rotation_residual = _quat_log(relative_q)
        rotation_residual_q = ste_quantize(rotation_residual, config.rotation_step)
        decoded_rotation = _quat_normalize(_quat_multiply(
            rep_rotation_q[group_for_member], _quat_exp(rotation_residual_q)
        ))
        rotation_q = rotation_q.index_copy(0, member_indices, decoded_rotation)

    features_dc_q = ste_quantize(features_dc, config.feature_step)
    features_rest_q = ste_quantize(features_rest, config.feature_step)
    opacity_raw_q = ste_quantize(opacity_raw, config.opacity_step)

    stream_names = (
        "rep_xyz", "member_xyz", "rep_scale", "member_scale",
        "rep_rotation", "member_rotation", "features_dc", "features_rest",
        "opacity",
    )
    rate_stats = _rate_stats(xyz, n, stream_names)
    if estimate_rate:
        stream_bits = {
            "rep_xyz": sampled_entropy_bits(rep_xyz_raw - bbox_min, xyz_absolute_step, config.rate_sample_size),
            "member_xyz": sampled_entropy_bits(xyz_residual, config.xyz_residual_step, config.rate_sample_size, center=0.0),
            "rep_scale": sampled_entropy_bits(rep_scale_raw, config.scale_step, config.rate_sample_size),
            "member_scale": sampled_entropy_bits(scale_residual, config.scale_step, config.rate_sample_size, center=0.0),
            "rep_rotation": sampled_entropy_bits(rep_rotation_raw, config.rotation_step, config.rate_sample_size),
            "member_rotation": sampled_entropy_bits(rotation_residual, config.rotation_step, config.rate_sample_size, center=0.0),
            "features_dc": sampled_entropy_bits(features_dc, config.feature_step, config.rate_sample_size),
            "features_rest": sampled_entropy_bits(features_rest, config.feature_step, config.rate_sample_size),
            "opacity": sampled_entropy_bits(opacity_raw, config.opacity_step, config.rate_sample_size),
        }
        constant_bits = xyz.new_tensor(
            float(config.header_bytes * 8 + representative_indices.numel() * 16)
        )
        total_bits = sum(stream_bits.values()) + constant_bits
        rate_stats = {
            "bits": total_bits,
            "bits_per_gaussian": total_bits / float(n),
            "geometry_bits": sum(stream_bits[name] for name in (
                "rep_xyz", "member_xyz", "rep_scale", "member_scale",
                "rep_rotation", "member_rotation",
            )),
            "appearance_bits": sum(stream_bits[name] for name in (
                "features_dc", "features_rest", "opacity",
            )),
            "constant_bits": constant_bits,
            "streams": stream_bits,
        }
    proxy = {
        "xyz": xyz_q,
        "scaling": torch.exp(scale_q),
        "rotation": rotation_q,
        "features_dc": features_dc_q,
        "features_rest": features_rest_q,
        "opacity_raw": opacity_raw_q,
    }
    return proxy, rate_stats


def build_hierarchical_rr_qat_proxy(
    xyz, log_scale, rotation_raw, features_dc, features_rest, opacity_raw,
    parents, kinds, config, estimate_rate=True,
):
    """RRGS2-exact root -> representative -> member geometry QAT proxy."""
    config.validate()
    n = int(xyz.shape[0])
    if n == 0 or parents.shape != (n,) or kinds.shape != (n,):
        raise ValueError("invalid RRGS2 QAT hierarchy")
    roots = torch.nonzero(kinds == 0, as_tuple=False).squeeze(1)
    children = torch.nonzero(kinds != 0, as_tuple=False).squeeze(1)
    if not int(roots.numel()) or bool((parents[children] < 0).any()):
        raise ValueError("RRGS2 hierarchy requires roots and valid child parents")

    rotation = _quat_normalize(rotation_raw)
    bbox_min = xyz.detach().amin(dim=0)
    bbox_max = xyz.detach().amax(dim=0)
    scene_extent = (bbox_max - bbox_min).max().clamp_min(1e-8)
    xyz_absolute_step = scene_extent / float((1 << config.xyz_absolute_bits) - 1)
    local_scale_floor = scene_extent / float(1 << 16)

    root_xyz_raw = xyz[roots]
    root_scale_raw = log_scale[roots]
    root_rotation_raw = rotation[roots]
    root_xyz_q = bbox_min + ste_quantize(
        root_xyz_raw - bbox_min, xyz_absolute_step
    )
    root_scale_q = ste_quantize(root_scale_raw, config.scale_step)
    root_rotation_q = _quat_normalize(
        ste_quantize(root_rotation_raw, config.rotation_step)
    )
    xyz_q = torch.zeros_like(xyz).index_copy(0, roots, root_xyz_q)
    scale_q = torch.zeros_like(log_scale).index_copy(0, roots, root_scale_q)
    rotation_q = torch.zeros_like(rotation).index_copy(0, roots, root_rotation_q)

    xyz_residuals = []
    scale_residuals = []
    rotation_residuals = []
    # Every representative parent is a root, and every member parent is a
    # representative. Processing kinds in order exactly mirrors the decoder.
    for kind in (1, 2):
        indices = torch.nonzero(kinds == kind, as_tuple=False).squeeze(1)
        if not int(indices.numel()):
            continue
        parent = parents[indices]
        parent_original_rotation = rotation[parent]
        delta = xyz[indices] - xyz[parent]
        local_xyz = torch.bmm(
            delta.unsqueeze(1), _quat_to_matrix(parent_original_rotation)
        ).squeeze(1)
        local_xyz = local_xyz / torch.maximum(
            torch.exp(log_scale[parent]),
            local_scale_floor.expand_as(log_scale[parent]),
        )
        local_xyz_q = ste_quantize(local_xyz, config.xyz_residual_step)
        decoded_local = local_xyz_q * torch.maximum(
            torch.exp(scale_q[parent]),
            local_scale_floor.expand_as(scale_q[parent]),
        )
        decoded_delta = torch.bmm(
            decoded_local.unsqueeze(1),
            _quat_to_matrix(rotation_q[parent]).transpose(1, 2),
        ).squeeze(1)
        xyz_q = xyz_q.index_copy(0, indices, xyz_q[parent] + decoded_delta)

        scale_residual = log_scale[indices] - log_scale[parent]
        scale_q = scale_q.index_copy(
            0, indices,
            scale_q[parent] + ste_quantize(scale_residual, config.scale_step),
        )
        relative_rotation = _quat_log(_quat_multiply(
            _quat_conjugate(parent_original_rotation), rotation[indices]
        ))
        decoded_rotation = _quat_normalize(_quat_multiply(
            rotation_q[parent],
            _quat_exp(ste_quantize(relative_rotation, config.rotation_step)),
        ))
        rotation_q = rotation_q.index_copy(0, indices, decoded_rotation)
        xyz_residuals.append(local_xyz)
        scale_residuals.append(scale_residual)
        rotation_residuals.append(relative_rotation)

    empty = xyz.new_empty((0, 3))
    child_xyz = torch.cat(xyz_residuals) if xyz_residuals else empty
    child_scale = torch.cat(scale_residuals) if scale_residuals else empty
    child_rotation = torch.cat(rotation_residuals) if rotation_residuals else empty
    features_dc_q = ste_quantize(features_dc, config.feature_step)
    features_rest_q = ste_quantize(features_rest, config.feature_step)
    opacity_raw_q = ste_quantize(opacity_raw, config.opacity_step)
    stream_names = (
        "root_xyz", "child_xyz", "root_scale", "child_scale",
        "root_rotation", "child_rotation", "features_dc", "features_rest",
        "opacity",
    )
    if not estimate_rate:
        return {
            "xyz": xyz_q,
            "scaling": torch.exp(scale_q),
            "rotation": rotation_q,
            "features_dc": features_dc_q,
            "features_rest": features_rest_q,
            "opacity_raw": opacity_raw_q,
        }, _rate_stats(xyz, n, stream_names)

    stream_bits = {
        "root_xyz": sampled_entropy_bits(
            root_xyz_raw - bbox_min, xyz_absolute_step, config.rate_sample_size
        ),
        "child_xyz": sampled_entropy_bits(
            child_xyz, config.xyz_residual_step, config.rate_sample_size, center=0.0
        ),
        "root_scale": sampled_entropy_bits(
            root_scale_raw, config.scale_step, config.rate_sample_size
        ),
        "child_scale": sampled_entropy_bits(
            child_scale, config.scale_step, config.rate_sample_size, center=0.0
        ),
        "root_rotation": sampled_entropy_bits(
            root_rotation_raw, config.rotation_step, config.rate_sample_size
        ),
        "child_rotation": sampled_entropy_bits(
            child_rotation, config.rotation_step, config.rate_sample_size, center=0.0
        ),
        "features_dc": sampled_entropy_bits(
            features_dc, config.feature_step, config.rate_sample_size
        ),
        "features_rest": sampled_entropy_bits(
            features_rest, config.feature_step, config.rate_sample_size
        ),
        "opacity": sampled_entropy_bits(
            opacity_raw, config.opacity_step, config.rate_sample_size
        ),
    }
    constant_bits = xyz.new_tensor(float(config.header_bytes * 8))
    total_bits = sum(stream_bits.values()) + constant_bits
    return {
        "xyz": xyz_q,
        "scaling": torch.exp(scale_q),
        "rotation": rotation_q,
        "features_dc": features_dc_q,
        "features_rest": features_rest_q,
        "opacity_raw": opacity_raw_q,
    }, {
        "bits": total_bits,
        "bits_per_gaussian": total_bits / float(n),
        "geometry_bits": sum(stream_bits[name] for name in (
            "root_xyz", "child_xyz", "root_scale", "child_scale",
            "root_rotation", "child_rotation",
        )),
        "appearance_bits": sum(stream_bits[name] for name in (
            "features_dc", "features_rest", "opacity",
        )),
        "constant_bits": constant_bits,
        "streams": stream_bits,
    }
