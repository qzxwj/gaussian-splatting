#!/usr/bin/env python3
"""
Scale-ratio distribution analysis for vanilla 3D Gaussian Splatting.

Reads trained PLY checkpoints directly (no GPU / Scene dependency),
computes a=s1/s2 and r=s2/s3 after sorting scales descending,
and produces 1-D histograms, joint heatmaps, and JSON statistics.

Statistical protocol aligned with ContextGS plot_scale_stats_all_views.py
for cross-method comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from plyfile import PlyData

# ---------- protocol constants (same as ContextGS) ----------
R_CLIP_LO = 1.0
R_CLIP_HI = 20.0
JOINT_ZOOM_LO = 1.0
JOINT_ZOOM_HI = 8.0
JOINT_VMIN = 3.0

# elongation bins used for bucketed statistics; open-ended tail via np.inf
A_BINS = [1, 1.5, 2, 3, 5, 8, 12, 20, 50, 100, 200, 500, 1000, 10000, np.inf]

# SH DC coefficient: f_dc = (RGB - 0.5) / C0, so RGB = C0 * f_dc + 0.5
C0 = 0.28209479177387814

# threshold below which AC (higher-order SH) is treated as zero
AC_EPS = 1e-8


# ------------------------------------------------------------------ #
#  PLY loading
# ------------------------------------------------------------------ #

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def load_gaussians_from_ply(ply_path: Path):
    """Return unfiltered arrays (s1, s2, s3, a, r, opacity, ac_energy, dc_rgb_energy).

    ac_energy:       L2 norm of all AC (higher-order SH) coefficients.
    dc_rgb_energy:   L2 norm of the DC color decoded into RGB space
                     (RGB = C0 * f_dc + 0.5), so the ratio ac/dc_rgb is a
                     view-dependence measure not distorted by the SH encoding
                     singularity at mid-grey.
    Opacity filtering is intentionally NOT applied here; callers filter via
    threshold masks so that sensitivity analysis over thresholds is possible.
    """
    print(f"  Reading {ply_path} ...")
    plydata = PlyData.read(str(ply_path))
    el = plydata.elements[0]

    # scales are stored in log-space
    scale_names = sorted(
        [p.name for p in el.properties if p.name.startswith("scale_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    assert len(scale_names) == 3, f"Expected 3 scale channels, got {len(scale_names)}"
    log_scales = np.stack(
        [np.asarray(el[n]) for n in scale_names], axis=1
    )  # [N, 3]
    scales = np.exp(log_scales)

    # opacity
    raw_opacity = np.asarray(el["opacity"])  # [N] (logit-space)
    opacity = sigmoid(raw_opacity)

    # SH color coefficients
    dc_names = sorted(
        [p.name for p in el.properties if p.name.startswith("f_dc_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    rest_names = sorted(
        [p.name for p in el.properties if p.name.startswith("f_rest_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    features_dc = np.stack([np.asarray(el[n]) for n in dc_names], axis=1)  # [N, 3]
    features_rest = np.stack([np.asarray(el[n]) for n in rest_names], axis=1)  # [N, 45]
    ac_energy = np.linalg.norm(features_rest, axis=1)  # [N]
    dc_rgb = C0 * features_dc + 0.5  # [N, 3] decoded RGB
    dc_rgb_energy = np.linalg.norm(dc_rgb, axis=1)  # [N]

    # descending sort -> s1 >= s2 >= s3
    scales_sorted = np.sort(scales, axis=1)[:, ::-1]
    s1 = scales_sorted[:, 0]
    s2 = scales_sorted[:, 1]
    s3 = scales_sorted[:, 2]

    a = s1 / np.clip(s2, 1e-8, None)
    r = s2 / np.clip(s3, 1e-8, None)
    return s1, s2, s3, a, r, opacity, ac_energy, dc_rgb_energy


# ------------------------------------------------------------------ #
#  Statistics
# ------------------------------------------------------------------ #

def summarize_ratio(v: np.ndarray) -> dict:
    if v.size == 0:
        return {"count": 0}
    v_clip = np.clip(v, R_CLIP_LO, R_CLIP_HI)
    return {
        "count": int(v.size),
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std()),
        "p10": float(np.percentile(v, 10)),
        "p25": float(np.percentile(v, 25)),
        "p50": float(np.percentile(v, 50)),
        "p75": float(np.percentile(v, 75)),
        "p90": float(np.percentile(v, 90)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "frac_near_1": float((v <= 1.05).mean()),
        "clipped": {
            "mean": float(v_clip.mean()),
            "median": float(np.median(v_clip)),
            "std": float(v_clip.std()),
            "p90": float(np.percentile(v_clip, 90)),
            "p99": float(np.percentile(v_clip, 99)),
            "frac_at_hi_clip": float((v >= R_CLIP_HI).mean()),
        },
    }


def summarize_scene(a: np.ndarray, r: np.ndarray) -> dict:
    in_zoom = (
        (a >= JOINT_ZOOM_LO)
        & (a <= JOINT_ZOOM_HI)
        & (r >= JOINT_ZOOM_LO)
        & (r <= JOINT_ZOOM_HI)
    )

    result = {
        "count": int(a.size),
        "a": summarize_ratio(a),
        "r": summarize_ratio(r),
        "joint_zoom": {
            "range": [JOINT_ZOOM_LO, JOINT_ZOOM_HI],
            "count_in_window": int(in_zoom.sum()),
            "frac_in_window": float(in_zoom.mean()) if a.size else None,
        },
    }

    # near-circular cross-section breakdown
    result["near_circular"] = {}
    for thresh in [1.01, 1.05, 1.1, 1.2, 1.5]:
        key = f"r_le_{thresh}"
        cnt = int((r <= thresh).sum())
        result["near_circular"][key] = {
            "count": cnt,
            "fraction": float(cnt / r.size) if r.size else None,
        }

    # elongated subset stats
    for tau in [3, 5, 8]:
        key = f"elongated_a_ge_{tau}"
        mask = a >= tau
        cnt = int(mask.sum())
        sub = {
            "count": cnt,
            "fraction": float(cnt / a.size) if a.size else None,
        }
        if cnt > 0:
            sub["r"] = summarize_ratio(r[mask])
        result[key] = sub

    return result


# ------------------------------------------------------------------ #
#  Plotting
# ------------------------------------------------------------------ #

def save_hist_a(a: np.ndarray, out_path: Path, title_suffix: str = ""):
    a_keep = a[(a >= R_CLIP_LO) & (a <= R_CLIP_HI)]
    frac = a_keep.size / a.size if a.size else 0
    edges = np.linspace(R_CLIP_LO, R_CLIP_HI, 81)
    hist, _ = np.histogram(a_keep, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(centers, hist, width=width, color="#4c72b0", alpha=0.9, align="center")
    ax.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="a=1")
    ax.set_title(
        f"Distribution of a = s1/s2 "
        f"(only a in [{R_CLIP_LO:g},{R_CLIP_HI:g}], "
        f"{a_keep.size}/{a.size}={100*frac:.1f}%){title_suffix}"
    )
    ax.set_xlabel("a")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


def save_hist_r(r: np.ndarray, out_path: Path, title_suffix: str = ""):
    r_clip = np.clip(r, R_CLIP_LO, R_CLIP_HI)
    edges = np.linspace(R_CLIP_LO, R_CLIP_HI, 81)
    hist, _ = np.histogram(r_clip, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(centers, hist, width=width, color="#4c72b0", alpha=0.9, align="center")
    ax.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="r=1")
    ax.set_title(
        f"Distribution of r = s2/s3 "
        f"(clipped to [{R_CLIP_LO:g}, {R_CLIP_HI:g}]){title_suffix}"
    )
    ax.set_xlabel("r")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


def save_joint(a: np.ndarray, r: np.ndarray, out_path: Path, bins: int = 160):
    mask = (
        np.isfinite(a)
        & np.isfinite(r)
        & (a >= JOINT_ZOOM_LO)
        & (a <= JOINT_ZOOM_HI)
        & (r >= JOINT_ZOOM_LO)
        & (r <= JOINT_ZOOM_HI)
    )
    aa, rr = a[mask], r[mask]

    H, _, _ = np.histogram2d(
        aa, rr, bins=bins,
        range=[[JOINT_ZOOM_LO, JOINT_ZOOM_HI], [JOINT_ZOOM_LO, JOINT_ZOOM_HI]],
    )
    Z = np.log10(H.T + 1.0)

    # adaptive vmin: use a quantile of non-zero bins so the heatmap is
    # informative even when total count is much smaller than ContextGS.
    nonzero_vals = Z[Z > 0]
    if nonzero_vals.size > 0:
        vmin = float(np.percentile(nonzero_vals, 25))
    else:
        vmin = 0.0

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(
        Z, origin="lower",
        extent=[JOINT_ZOOM_LO, JOINT_ZOOM_HI, JOINT_ZOOM_LO, JOINT_ZOOM_HI],
        aspect="auto", cmap="magma", interpolation="nearest",
        vmin=vmin,
    )
    ax.axhline(1.0, color="0.7", linestyle="--", linewidth=1.2, label="r=1")
    ax.set_xlim(JOINT_ZOOM_LO, JOINT_ZOOM_HI)
    ax.set_ylim(JOINT_ZOOM_LO, JOINT_ZOOM_HI)
    ax.set_xlabel("a = s1 / s2")
    ax.set_ylabel("r = s2 / s3")
    ax.set_title(
        f"Joint a vs r (zoom a in [{JOINT_ZOOM_LO:g},{JOINT_ZOOM_HI:g}], "
        f"r in [{JOINT_ZOOM_LO:g},{JOINT_ZOOM_HI:g}])"
    )
    ax.legend(loc="upper right", fontsize=9)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$\log_{10}(\mathrm{count}+1)$")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ #
#  Opacity vs elongation analysis
# ------------------------------------------------------------------ #


def save_opacity_vs_a(a: np.ndarray, opacity: np.ndarray, out_path: Path, title_suffix: str = ""):
    """Hexbin of log10(a) vs opacity, plus median/IQR opacity curve per a bin."""
    a_log = np.log10(np.clip(a, 1.0, None))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- hexbin (log-count color scale) ---
    hb = ax1.hexbin(a_log, opacity, gridsize=80, cmap="magma", mincnt=1,
                    norm=LogNorm(), alpha=0.85)
    ax1.set_xlabel("log10(a) = log10(s1/s2)")
    ax1.set_ylabel("opacity")
    ax1.set_title(f"Opacity vs elongation (hexbin){title_suffix}")
    ax1.set_xlim(0, 8)
    ax1.set_ylim(0, 1)
    fig.colorbar(hb, ax=ax1, label="count (log)")

    # --- bucketed median curve with IQR band and P10/P90 dashed ---
    centers, med, q25, q75, q10, q90, counts = _bucket_curve(a, opacity)
    valid = ~np.isnan(med)
    ax2.plot(centers[valid], med[valid], marker="o", color="#4c72b0",
             linestyle="-", linewidth=1.5, label="median opacity")
    ax2.fill_between(centers[valid], q25[valid], q75[valid], alpha=0.2,
                     color="#4c72b0", label="P25-P75")
    ax2.plot(centers[valid], q10[valid], linestyle=":", linewidth=1.0,
             color="#4c72b0", alpha=0.7, label="P10")
    ax2.plot(centers[valid], q90[valid], linestyle=":", linewidth=1.0,
             color="#4c72b0", alpha=0.7, label="P90")
    ax2.set_xscale("log")
    ax2.set_xlabel("a = s1/s2 (log scale)")
    ax2.set_ylabel("opacity")
    ax2.set_title(f"Opacity per a bin (median + IQR){title_suffix}")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=9)

    # annotate counts
    for x_, c_ in zip(centers[valid], counts[valid]):
        ax2.annotate(f"{c_}", (x_, 0.97), textcoords="offset points",
                     xytext=(0, -8), fontsize=7, ha="center", alpha=0.6)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


def summarize_opacity_vs_a(a: np.ndarray, opacity: np.ndarray) -> dict:
    """Spearman correlation + quantile-bucketed opacity stats."""
    from scipy.stats import spearmanr

    sr = spearmanr(a, opacity)
    return {
        "spearman_rho": float(sr.statistic),
        "buckets": _bucket_stats(a, opacity),
    }


# ------------------------------------------------------------------ #
#  AC (higher-order SH) vs elongation analysis
# ------------------------------------------------------------------ #


def _bucket_key(lo: float, hi: float) -> str:
    lo_s = f"{lo:.0f}" if lo == int(lo) else f"{lo:.1f}"
    hi_s = "inf" if hi == np.inf else (f"{hi:.0f}" if hi == int(hi) else f"{hi:.1f}")
    return f"a_[{lo_s},{hi_s})"


def _bucket_mask(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi == np.inf:
        return a >= lo
    return (a >= lo) & (a < hi)


def _bucket_center(a: np.ndarray, mask: np.ndarray, lo: float, hi: float) -> float:
    """Geometric center for finite bins; median of in-bin a for open tail."""
    if hi == np.inf:
        return float(np.median(a[mask])) if mask.any() else float(lo)
    return float(np.sqrt(lo * hi))


def _bucket_stats(a: np.ndarray, value: np.ndarray) -> dict:
    """Quantile-based stats of `value` per a bin (bins defined by A_BINS)."""
    buckets = {}
    total = a.size
    for i in range(len(A_BINS) - 1):
        lo, hi = A_BINS[i], A_BINS[i + 1]
        mask = _bucket_mask(a, lo, hi)
        c = int(mask.sum())
        if c == 0:
            continue
        key = _bucket_key(lo, hi)
        buckets[key] = {
            "count": c,
            "fraction": float(c / total),
            "median": float(np.median(value[mask])),
            "p25": float(np.percentile(value[mask], 25)),
            "p75": float(np.percentile(value[mask], 75)),
            "p10": float(np.percentile(value[mask], 10)),
            "p90": float(np.percentile(value[mask], 90)),
            "mean": float(value[mask].mean()),
            "std": float(value[mask].std()),
        }
    return buckets


def _bucket_curve(a: np.ndarray, value: np.ndarray):
    """Return (centers, median, p25, p75, p10, p90, counts) per a bin."""
    centers, med, lo_q, hi_q, lo10, hi90, counts = [], [], [], [], [], [], []
    for i in range(len(A_BINS) - 1):
        lo, hi = A_BINS[i], A_BINS[i + 1]
        mask = _bucket_mask(a, lo, hi)
        c = int(mask.sum())
        centers.append(_bucket_center(a, mask, lo, hi))
        counts.append(c)
        if c > 0:
            v = value[mask]
            med.append(float(np.median(v)))
            lo_q.append(float(np.percentile(v, 25)))
            hi_q.append(float(np.percentile(v, 75)))
            lo10.append(float(np.percentile(v, 10)))
            hi90.append(float(np.percentile(v, 90)))
        else:
            med.append(np.nan)
            lo_q.append(np.nan)
            hi_q.append(np.nan)
            lo10.append(np.nan)
            hi90.append(np.nan)
    return (
        np.array(centers), np.array(med), np.array(lo_q), np.array(hi_q),
        np.array(lo10), np.array(hi90), np.array(counts),
    )


def summarize_ac_vs_a(a: np.ndarray, ac_energy: np.ndarray, dc_rgb_energy: np.ndarray) -> dict:
    """AC-vs-elongation statistics, split into zero-AC and positive-AC parts.

    Two separate questions (zero-AC Gaussians are excluded from all magnitude
    statistics so every statistic is on the same positive-AC population):
      1) P(AC=0 | a): zero-AC fraction, overall and per a bin;
      2) magnitude given AC>0: Spearman + quantile-bucketed AC energy and
         AC/DC ratio. Spearman is computed on raw values (log is a monotone
         transform and does not change Spearman's rho).
    """
    from scipy.stats import spearmanr

    zero_mask = ac_energy <= AC_EPS
    positive_mask = ~zero_mask & np.isfinite(ac_energy)

    # ---- question 1: zero-AC fraction ----
    zero_total = float(zero_mask.mean()) if a.size else None
    zero_buckets = {}
    for i in range(len(A_BINS) - 1):
        lo, hi = A_BINS[i], A_BINS[i + 1]
        mask = _bucket_mask(a, lo, hi)
        c = int(mask.sum())
        if c == 0:
            continue
        zero_buckets[_bucket_key(lo, hi)] = {
            "count": c,
            "zero_count": int(zero_mask[mask].sum()),
            "zero_fraction": float(zero_mask[mask].mean()),
        }

    # ---- question 2: magnitude given AC>0 ----
    a_pos = a[positive_mask]
    ac_pos = ac_energy[positive_mask]
    dc_pos = dc_rgb_energy[positive_mask]
    ac_dc_ratio = ac_pos / np.clip(dc_pos, 1e-4, None)

    def _spearman(x, y):
        if x.size < 10:
            return {"rho": None, "count": int(x.size)}
        sr = spearmanr(x, y)
        return {"rho": float(sr.statistic), "count": int(x.size)}

    return {
        "n_gaussians": int(a.size),
        "zero_ac": {
            "count": int(zero_mask.sum()),
            "fraction": zero_total,
            "per_a_bin": zero_buckets,
        },
        "positive_ac": {
            "count": int(positive_mask.sum()),
            "fraction": float(positive_mask.mean()) if a.size else None,
            "spearman_ac_vs_a": _spearman(a_pos, ac_pos),
            "spearman_ac_dc_ratio_vs_a": _spearman(a_pos, ac_dc_ratio),
        },
        "ac_energy": {
            "mean": float(ac_pos.mean()),
            "median": float(np.median(ac_pos)),
            "p90": float(np.percentile(ac_pos, 90)),
            "buckets": _bucket_stats(a_pos, ac_pos),
        },
        "ac_dc_ratio": {
            "mean": float(ac_dc_ratio.mean()),
            "median": float(np.median(ac_dc_ratio)),
            "p90": float(np.percentile(ac_dc_ratio, 90)),
            "buckets": _bucket_stats(a_pos, ac_dc_ratio),
        },
    }


def summarize_fisher_z(rhos: list[float | None]) -> dict | None:
    """Scene-level meta-correlation via Fisher z (inverse-variance style weights).

    rho_i are per-scene Spearman correlations. Heterogeneity across scenes is
    reported as the min/max range instead of a pooled p-value.
    """
    valid = [r for r in rhos if r is not None]
    if len(valid) < 2:
        return None
    z = np.arctanh(np.clip(valid, -0.999999, 0.999999))
    rho_meta = float(np.tanh(z.mean()))
    return {
        "rho_meta": rho_meta,
        "rho_per_scene": valid,
        "rho_min": float(min(valid)),
        "rho_max": float(max(valid)),
        "n_scenes": len(valid),
    }


def save_ac_vs_a(a: np.ndarray, ac_energy: np.ndarray, dc_rgb_energy: np.ndarray,
                 out_path: Path, title_suffix: str = ""):
    """Four-panel AC analysis: hexbin, AC energy, AC/DC ratio, zero-AC rate.

    Hexbin and magnitude curves use the positive-AC population only;
    the zero-AC fraction is reported separately per a bin.
    """
    zero_mask = ac_energy <= AC_EPS
    pos = ~zero_mask & np.isfinite(ac_energy)
    a_pos = a[pos]
    ac_pos = ac_energy[pos]
    ratio = ac_pos / np.clip(dc_rgb_energy[pos], 1e-4, None)

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 10))

    # --- (a) hexbin: log a vs log AC energy, positive only, log-count ---
    hb = ax1.hexbin(np.log10(np.clip(a_pos, 1.0, None)),
                    np.log10(np.clip(ac_pos, 1e-8, None)),
                    gridsize=80, cmap="magma", mincnt=1, norm=LogNorm(), alpha=0.85)
    ax1.set_xlabel("log10(a)")
    ax1.set_ylabel("log10(AC energy)")
    ax1.set_title(f"(a) AC energy vs a (AC>0){title_suffix}")
    ax1.set_xlim(0, 8)
    ax1.set_ylim(-8, 1)
    fig.colorbar(hb, ax=ax1, label="count (log)")

    # --- (b) AC energy: median + IQR per a bin ---
    centers, med, q25, q75, q10, q90, counts = _bucket_curve(a_pos, ac_pos)
    valid = ~np.isnan(med)
    ax2.plot(centers[valid], med[valid], marker="o", color="#c44e52",
             linestyle="-", linewidth=1.5, label="median AC energy")
    ax2.fill_between(centers[valid], q25[valid], q75[valid], alpha=0.2,
                     color="#c44e52", label="P25-P75")
    ax2.plot(centers[valid], q10[valid], linestyle=":", linewidth=1.0,
             color="#c44e52", alpha=0.7, label="P10")
    ax2.plot(centers[valid], q90[valid], linestyle=":", linewidth=1.0,
             color="#c44e52", alpha=0.7, label="P90")
    ax2.set_xscale("log")
    ax2.set_xlabel("a (log scale)")
    ax2.set_ylabel("AC energy")
    ax2.set_title(f"(b) AC energy per a bin (AC>0){title_suffix}")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)

    # --- (c) AC/DC ratio: median + IQR per a bin ---
    centers_r, med_r, q25_r, q75_r, q10_r, q90_r, counts_r = _bucket_curve(a_pos, ratio)
    valid_r = ~np.isnan(med_r)
    ax3.plot(centers_r[valid_r], med_r[valid_r], marker="s", color="#4c72b0",
             linestyle="-", linewidth=1.5, label="median AC/DC ratio")
    ax3.fill_between(centers_r[valid_r], q25_r[valid_r], q75_r[valid_r], alpha=0.2,
                     color="#4c72b0", label="P25-P75")
    ax3.plot(centers_r[valid_r], q10_r[valid_r], linestyle=":", linewidth=1.0,
             color="#4c72b0", alpha=0.7, label="P10")
    ax3.plot(centers_r[valid_r], q90_r[valid_r], linestyle=":", linewidth=1.0,
             color="#4c72b0", alpha=0.7, label="P90")
    ax3.set_xscale("log")
    ax3.set_xlabel("a (log scale)")
    ax3.set_ylabel("AC/DC ratio")
    ax3.set_title(f"(c) AC/DC ratio per a bin (AC>0){title_suffix}")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=9)

    # --- (d) zero-AC fraction per a bin ---
    z_centers, z_frac = [], []
    for i in range(len(A_BINS) - 1):
        lo, hi = A_BINS[i], A_BINS[i + 1]
        mask = _bucket_mask(a, lo, hi)
        c = int(mask.sum())
        if c == 0:
            continue
        z_centers.append(_bucket_center(a, mask, lo, hi))
        z_frac.append(float(zero_mask[mask].mean()))
    ax4.plot(z_centers, z_frac, marker="^", color="#55a868",
             linestyle="-", linewidth=1.5, label="zero-AC fraction")
    ax4.set_xscale("log")
    ax4.set_xlabel("a (log scale)")
    ax4.set_ylabel("P(AC=0 | a)")
    ax4.set_title(f"(d) Zero-AC fraction per a bin{title_suffix}")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ #
#  Scene resolution helpers
# ------------------------------------------------------------------ #

TANDT_SCENES = {"train", "truck"}
BLENDING_SCENES = {"playroom", "drjohnson"}


def resolve_ply_path(scene: str, model_root_tt: Path, model_root_bl: Path, iteration: int) -> Path:
    if scene in TANDT_SCENES:
        root = model_root_tt / scene
    elif scene in BLENDING_SCENES:
        root = model_root_bl / scene
    else:
        raise ValueError(
            f"Unknown scene '{scene}'. "
            f"T&T scenes: {TANDT_SCENES}, Blending scenes: {BLENDING_SCENES}"
        )
    return root / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def build_parser():
    parser = argparse.ArgumentParser(
        description="Scale-ratio distribution analysis for vanilla 3DGS"
    )
    parser.add_argument(
        "--scenes", type=str, default="train,truck,playroom,drjohnson",
        help="Comma-separated scene names",
    )
    parser.add_argument(
        "--model_root_tt", type=str, default="eval/tandt",
        help="Root directory for T&T trained models",
    )
    parser.add_argument(
        "--model_root_bl", type=str, default="eval/blending",
        help="Root directory for Blending trained models",
    )
    parser.add_argument(
        "--out_dir", type=str, default="outputs/scale_ratio_analysis",
        help="Output directory for plots and JSON",
    )
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument(
        "--opacity_thresholds", type=str, default="0,0.01,0.05,0.10",
        help="Comma-separated sigmoid-opacity thresholds for sensitivity analysis; "
             "the first is the main threshold used for full statistics and plots",
    )
    parser.add_argument("--bins", type=int, default=80, help="1-D histogram bins")
    parser.add_argument("--joint_bins", type=int, default=160, help="2-D joint heatmap bins")
    return parser


def main():
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_root_tt = Path(args.model_root_tt)
    model_root_bl = Path(args.model_root_bl)

    thresholds = [float(x) for x in args.opacity_thresholds.split(",") if x.strip()]
    if not thresholds:
        raise ValueError("--opacity_thresholds must contain at least one value")
    main_thresh = thresholds[0]

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    summary = {
        "method": "vanilla_3DGS",
        "iteration": args.iteration,
        "main_opacity_threshold": main_thresh,
        "opacity_thresholds": thresholds,
        "protocol": {
            "a": "s1/s2 after descending sort of 3 scales",
            "r": "s2/s3 after descending sort of 3 scales",
            "hist_range": [R_CLIP_LO, R_CLIP_HI],
            "joint_zoom_range": [JOINT_ZOOM_LO, JOINT_ZOOM_HI],
            "ac_ratio_denominator": "L2 norm of DC color decoded to RGB (C0*f_dc+0.5)",
            "zero_ac_eps": AC_EPS,
            "note": "Spearman computed on raw values; rho per scene is the unit of analysis; "
                    "combined pooled-by-gaussian is labeled separately from scene-balanced meta",
        },
        "scenes": {},
        "sensitivity_by_threshold": {},
    }

    combined_a_list: list[np.ndarray] = []
    combined_r_list: list[np.ndarray] = []
    combined_opacity_list: list[np.ndarray] = []
    combined_ac_list: list[np.ndarray] = []
    combined_dc_list: list[np.ndarray] = []

    for scene in scenes:
        print(f"\n=== Scene: {scene} ===")
        ply_path = resolve_ply_path(scene, model_root_tt, model_root_bl, args.iteration)
        if not ply_path.exists():
            print(f"  SKIP: PLY not found at {ply_path}")
            continue

        s1, s2, s3, a, r, opacity, ac_energy, dc_rgb_energy = load_gaussians_from_ply(
            ply_path
        )
        n_before = a.size
        print(f"  Total Gaussians (unfiltered): {n_before}")

        # ---- threshold sensitivity: core correlations at every threshold ----
        for th in thresholds:
            mask = opacity >= th
            n_after = int(mask.sum())
            if n_after < 100:
                sens = {"count_before": n_before, "count_after": n_after,
                        "kept_fraction": float(n_after / n_before)}
            else:
                a_m, op_m = a[mask], opacity[mask]
                ac_m, dc_m = ac_energy[mask], dc_rgb_energy[mask]
                from scipy.stats import spearmanr
                rho_op = float(spearmanr(a_m, op_m).statistic)
                rho_ac = float(spearmanr(a_m[ac_m > AC_EPS],
                                         ac_m[ac_m > AC_EPS]).statistic)
                sens = {
                    "count_before": n_before,
                    "count_after": n_after,
                    "kept_fraction": float(n_after / n_before),
                    "spearman_opacity_vs_a": rho_op,
                    "spearman_ac_vs_a_positive": rho_ac,
                }
            summary["sensitivity_by_threshold"].setdefault(f"thresh_{th:g}", {})[scene] = sens

        # ---- main threshold: full statistics and plots ----
        keep = opacity >= main_thresh
        a_m = a[keep]
        r_m = r[keep]
        op_m = opacity[keep]
        ac_m = ac_energy[keep]
        dc_m = dc_rgb_energy[keep]
        print(f"  Main threshold {main_thresh}: {a_m.size} / {n_before} kept "
              f"({100*a_m.size/n_before:.1f}%)")

        # per-scene summary
        summary["scenes"][scene] = summarize_scene(a_m, r_m)
        summary["scenes"][scene]["opacity_vs_a"] = summarize_opacity_vs_a(a_m, op_m)
        summary["scenes"][scene]["ac_vs_a"] = summarize_ac_vs_a(a_m, ac_m, dc_m)
        summary["scenes"][scene]["count_before_filter"] = n_before
        summary["scenes"][scene]["count_after_filter"] = int(a_m.size)
        summary["scenes"][scene]["kept_fraction"] = float(a_m.size / n_before)

        # per-scene plots
        save_hist_a(a_m, out_dir / f"{scene}_hist_a.png", title_suffix=f"\n{scene}")
        save_hist_r(r_m, out_dir / f"{scene}_hist_r.png", title_suffix=f"\n{scene}")
        save_joint(a_m, r_m, out_dir / f"{scene}_joint_a_r.png", bins=args.joint_bins)
        save_opacity_vs_a(a_m, op_m, out_dir / f"{scene}_opacity_vs_a.png",
                          title_suffix=f"\n{scene}")
        save_ac_vs_a(a_m, ac_m, dc_m, out_dir / f"{scene}_ac_vs_a.png",
                     title_suffix=f"\n{scene}")
        print(f"  Saved plots for {scene}")

        combined_a_list.append(a_m)
        combined_r_list.append(r_m)
        combined_opacity_list.append(op_m)
        combined_ac_list.append(ac_m)
        combined_dc_list.append(dc_m)

    # combined
    if combined_a_list:
        print("\n=== Combined (pooled by gaussian) ===")
        all_a = np.concatenate(combined_a_list, axis=0)
        all_r = np.concatenate(combined_r_list, axis=0)
        all_opacity = np.concatenate(combined_opacity_list, axis=0)
        all_ac = np.concatenate(combined_ac_list, axis=0)
        all_dc = np.concatenate(combined_dc_list, axis=0)
        print(f"  Total Gaussians: {all_a.size}")

        summary["combined"] = summarize_scene(all_a, all_r)
        summary["combined"]["pooling"] = "pooled_by_gaussian"
        summary["combined"]["opacity_vs_a"] = summarize_opacity_vs_a(all_a, all_opacity)
        summary["combined"]["ac_vs_a"] = summarize_ac_vs_a(all_a, all_ac, all_dc)
        save_hist_a(all_a, out_dir / "combined_hist_a.png", title_suffix="\ncombined")
        save_hist_r(all_r, out_dir / "combined_hist_r.png", title_suffix="\ncombined")
        save_joint(all_a, all_r, out_dir / "combined_joint_a_r.png", bins=args.joint_bins)
        save_opacity_vs_a(all_a, all_opacity, out_dir / "combined_opacity_vs_a.png",
                          title_suffix="\ncombined")
        save_ac_vs_a(all_a, all_ac, all_dc, out_dir / "combined_ac_vs_a.png",
                     title_suffix="\ncombined")
        print("  Saved combined plots")

        # ---- scene-balanced meta-correlation via Fisher z ----
        rho_op = [s["opacity_vs_a"]["spearman_rho"]
                  for s in summary["scenes"].values()]
        rho_ac = [s["ac_vs_a"]["positive_ac"]["spearman_ac_vs_a"]["rho"]
                  for s in summary["scenes"].values()]
        rho_ratio = [s["ac_vs_a"]["positive_ac"]["spearman_ac_dc_ratio_vs_a"]["rho"]
                     for s in summary["scenes"].values()]
        summary["scene_balanced"] = {
            "pooling": "scene_equal_weight_fisher_z",
            "opacity_vs_a": summarize_fisher_z(rho_op),
            "ac_vs_a": summarize_fisher_z(rho_ac),
            "ac_dc_ratio_vs_a": summarize_fisher_z(rho_ratio),
        }

    # write summary
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
