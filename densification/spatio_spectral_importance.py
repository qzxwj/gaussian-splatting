"""Spatio-spectral per-Gaussian importance for growth allocation."""

from dataclasses import dataclass

import torch


def frequency_weights(height, width, gamma, device, dtype):
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype)
    fx = torch.fft.rfftfreq(width, device=device, dtype=dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    weights = (radius / radius.max().clamp_min(1e-8)).pow(float(gamma))
    weights[0, 0] = 0.0
    return weights


def _per_gaussian_score(grads, n_points):
    score = None
    for grad in grads:
        if grad is None:
            continue
        component = grad.reshape(n_points, -1).square().mean(dim=1)
        score = component if score is None else score + component
    if score is None:
        raise RuntimeError("spatio-spectral importance loss produced no Gaussian parameter gradients")
    return score


def _normalize(score):
    score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    return score / torch.linalg.vector_norm(score).clamp_min(1e-12)


def sample_cameras(cameras, n_views):
    if not cameras:
        raise ValueError("At least one training camera is required for spatio-spectral importance")
    n_views = min(int(n_views), len(cameras))
    if n_views == 1:
        return [cameras[0]]
    indices = torch.linspace(0, len(cameras) - 1, n_views).round().long().tolist()
    return [cameras[index] for index in indices]


@dataclass(frozen=True)
class SpatioSpectralConfig:
    gradient_views: int = 2
    lambda_spatial: float = 0.5
    lambda_frequency: float = 0.5
    gamma_frequency: float = 2.0

    @classmethod
    def from_args(cls, args):
        return cls(
            gradient_views=int(args.densification_spatio_spectral_views),
            lambda_spatial=float(args.spatio_spectral_lambda_spatial),
            lambda_frequency=float(args.spatio_spectral_lambda_frequency),
            gamma_frequency=float(args.spatio_spectral_gamma_frequency),
        )

    def validate(self):
        if self.gradient_views <= 0:
            raise ValueError("densification_spatio_spectral_views must be positive")
        if self.lambda_spatial < 0 or self.lambda_frequency < 0:
            raise ValueError("spatio-spectral importance weights must be non-negative")
        if self.lambda_spatial + self.lambda_frequency <= 0:
            raise ValueError("at least one spatio-spectral importance weight must be positive")
        if self.gamma_frequency <= 0:
            raise ValueError("spatio_spectral_gamma_frequency must be positive")


class SpatioSpectralImportance:
    def __init__(self, config: SpatioSpectralConfig):
        config.validate()
        weight_sum = config.lambda_spatial + config.lambda_frequency
        self.lambda_spatial = config.lambda_spatial / weight_sum
        self.lambda_frequency = config.lambda_frequency / weight_sum
        self.gamma_frequency = config.gamma_frequency
        self.gradient_views = config.gradient_views

    @staticmethod
    def _parameters(gaussians):
        return (
            gaussians._xyz,
            gaussians._features_dc,
            gaussians._features_rest,
            gaussians._opacity,
            gaussians._scaling,
            gaussians._rotation,
        )

    @staticmethod
    def _render(camera, gaussians, render_func, pipe, background, separate_sh, use_trained_exp):
        image = render_func(
            camera,
            gaussians,
            pipe,
            background,
            separate_sh=separate_sh,
            use_trained_exp=use_trained_exp,
        )["render"]
        gt = camera.original_image.to(device=image.device, dtype=image.dtype)
        if camera.alpha_mask is not None:
            mask = camera.alpha_mask.to(device=image.device, dtype=image.dtype)
            image = image * mask
            gt = gt * mask
        if use_trained_exp:
            image = image[..., image.shape[-1] // 2 :]
            gt = gt[..., gt.shape[-1] // 2 :]
        return image, gt

    def compute(self, gaussians, cameras, render_func, pipe, background,
                separate_sh=False, use_trained_exp=False):
        selected = sample_cameras(cameras, self.gradient_views)
        params = self._parameters(gaussians)
        n_points = int(gaussians.get_xyz.shape[0])
        spatial_total = torch.zeros(n_points, device=gaussians.get_xyz.device)
        frequency_total = torch.zeros_like(spatial_total)

        with torch.enable_grad():
            for camera in selected:
                image, gt = self._render(
                    camera, gaussians, render_func, pipe, background,
                    separate_sh, use_trained_exp,
                )
                spatial_loss = torch.abs(image - gt).mean()
                spatial_grads = torch.autograd.grad(
                    spatial_loss, params, allow_unused=True, retain_graph=False
                )
                spatial_total += _per_gaussian_score(spatial_grads, n_points).detach()

                image, gt = self._render(
                    camera, gaussians, render_func, pipe, background,
                    separate_sh, use_trained_exp,
                )
                image_gray = image.mean(dim=0)
                gt_gray = gt.mean(dim=0)
                rendered_fft = torch.fft.rfft2(image_gray, norm="ortho")
                target_fft = torch.fft.rfft2(gt_gray, norm="ortho")
                weights = frequency_weights(
                    image_gray.shape[-2], image_gray.shape[-1],
                    self.gamma_frequency, image.device, image.dtype,
                )
                frequency_loss = (weights * (rendered_fft - target_fft).abs().square()).mean()
                frequency_grads = torch.autograd.grad(
                    frequency_loss, params, allow_unused=True, retain_graph=False
                )
                frequency_total += _per_gaussian_score(frequency_grads, n_points).detach()

        spatial = _normalize(spatial_total / len(selected))
        frequency = _normalize(frequency_total / len(selected))
        fused = _normalize(
            self.lambda_spatial * spatial + self.lambda_frequency * frequency
        )
        return fused, {
            "spatial_min": float(spatial.min().item()),
            "spatial_max": float(spatial.max().item()),
            "frequency_min": float(frequency.min().item()),
            "frequency_max": float(frequency.max().item()),
            "spatio_spectral_min": float(fused.min().item()),
            "spatio_spectral_max": float(fused.max().item()),
            "gradient_views": len(selected),
        }
