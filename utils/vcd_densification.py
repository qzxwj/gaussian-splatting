"""
VCD (Multi-view Consistent Densification) score for Change-Splatting.

Only computes per-Gaussian s_d. Clone/split stays in densify_and_prune.

At each densification event:
  sample K training views without replacement
  -> render RGB, per-pixel L1 (channel-mean of |pred-gt|)
  -> min-max normalize, metric_map = I(M > tau)
  -> rasterize both the high-error mask and an all-ones footprint mask
  -> s_d = high-error footprint hits / total projected-footprint hits

"""

import torch
from gaussian_renderer import render


def minmax_normalize(tensor, eps=1e-8):
    t_min = tensor.min()
    t_max = tensor.max()
    return (tensor - t_min) / (t_max - t_min + eps)


def sample_training_views(cameras, K):
    """Sample K cameras without replacement from a training-view list copy."""
    n_views = len(cameras)
    if n_views == 0:
        raise ValueError("VCD requires at least one training camera")
    k = min(int(K), n_views)
    indices = torch.randperm(n_views)[:k].tolist()
    return [cameras[i] for i in indices], k


def compute_vcd_score(
    gaussians,
    cameras,
    pipe,
    background,
    K=10,
    tau=0.1,
    separate_sh=False,
    use_trained_exp=False,
):
    """Compute per-Gaussian VCD recall scores without changing the model."""
    sampled_views, k_used = sample_training_views(cameras, K)
    n_gaussians = int(gaussians.get_xyz.shape[0])
    high_error_counts = torch.zeros(n_gaussians, device="cuda", dtype=torch.float32)
    footprint_counts = torch.zeros_like(high_error_counts)

    with torch.no_grad():
        for view in sampled_views:
            rgb_pkg = render(
                view,
                gaussians,
                pipe,
                background,
                separate_sh=separate_sh,
                use_trained_exp=use_trained_exp,
            )
            rendered = rgb_pkg["render"]
            gt = view.original_image.to(device=rendered.device, dtype=rendered.dtype)

            error_hw3 = (rendered - gt).abs()
            e_hw = error_hw3.mean(dim=0)
            metric_map = (minmax_normalize(e_hw) > tau).to(torch.int32)

            count_pkg = render(
                view,
                gaussians,
                pipe,
                background,
                separate_sh=separate_sh,
                use_trained_exp=use_trained_exp,
                get_flag=True,
                metric_map=metric_map,
            )
            counts = count_pkg["accum_metric_counts"]
            if counts is None:
                raise RuntimeError(
                    "Rasterizer returned no accum_metric_counts. "
                    "Rebuild change-splatting/submodules/diff-gaussian-rasterization."
                )
            if int(counts.shape[0]) != n_gaussians:
                raise RuntimeError(
                    f"metric_count length {int(counts.shape[0])} != N={n_gaussians}"
                )
            high_error_counts += counts.to(dtype=torch.float32)

            footprint_pkg = render(
                view,
                gaussians,
                pipe,
                background,
                separate_sh=separate_sh,
                use_trained_exp=use_trained_exp,
                get_flag=True,
                metric_map=torch.ones_like(metric_map),
            )
            total = footprint_pkg["accum_metric_counts"]
            if total is None or int(total.shape[0]) != n_gaussians:
                raise RuntimeError("Rasterizer returned invalid total footprint counts")
            footprint_counts += total.to(dtype=torch.float32)

    # A fraction rather than a raw pixel count prevents large projected
    # Gaussians from being classified as high-error merely due to footprint area.
    score = high_error_counts / footprint_counts.clamp_min(1.0)
    return torch.where(footprint_counts > 0, score, torch.zeros_like(score))
