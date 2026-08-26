#!/usr/bin/env python3
"""
Hypothesis 1: elongated Gaussians have different appearance distributions.

Test  P(A | a>=tau) != P(A | a<tau)  for tau in {3, 5, 8}, where A is:
  - opacity                 (continuous, [0,1])
  - AC zero indicator       (binary)
  - AC energy               (continuous, AC>0 only)
  - per-SH-degree energy    (l=1,2,3 bands, AC>0 only)
  - AC PCA latent           (first 8 PCs, AC>0 only)
  - AC coefficient entropy  (per-Gaussian energy entropy, AC>0 only)

With millions of Gaussians every p-value is trivially significant, so the
decision relies on effect sizes (Cliff's delta / KS D / proportion diff)
plus cross-scene sign agreement instead of p-values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_scale_ratio import (  # noqa: E402
    AC_EPS,
    resolve_ply_path,
    sigmoid,
)

DEFAULT_TAUS = [3.0, 5.0, 8.0]
MAIN_TAU = 5.0
PCA_COMPONENTS = 8
PCA_SAMPLE = 100_000
MAX_TEST_N = 200_000  # cap per-group sample size for KS / Mann-Whitney
RNG_SEED = 0

# SH coefficient layout in f_rest: base-major, 3 RGB channels per basis
# (features_rest [N, 3, 15] -> transpose -> [N, 15, 3] -> flatten [N, 45])
SH_DEGREE_SLICES = [
    ("l1", 0, 9),
    ("l2", 9, 24),
    ("l3", 24, 45),
]


# ------------------------------------------------------------------ #
#  PLY loading (own loader: needs raw SH coefficients)
# ------------------------------------------------------------------ #

def load_ply_with_sh(ply_path: Path):
    """Return unfiltered (a, opacity, features_rest) arrays."""
    from plyfile import PlyData

    print(f"  Reading {ply_path} ...")
    plydata = PlyData.read(str(ply_path))
    el = plydata.elements[0]

    scale_names = sorted(
        [p.name for p in el.properties if p.name.startswith("scale_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    log_scales = np.stack([np.asarray(el[n]) for n in scale_names], axis=1)
    scales = np.exp(log_scales)

    opacity = sigmoid(np.asarray(el["opacity"]))

    rest_names = sorted(
        [p.name for p in el.properties if p.name.startswith("f_rest_")],
        key=lambda x: int(x.split("_")[-1]),
    )
    features_rest = np.stack([np.asarray(el[n]) for n in rest_names], axis=1)

    scales_sorted = np.sort(scales, axis=1)[:, ::-1]
    a = scales_sorted[:, 0] / np.clip(scales_sorted[:, 1], 1e-8, None)
    return a, opacity, features_rest


# ------------------------------------------------------------------ #
#  Test statistics
# ------------------------------------------------------------------ #

def _capped(x: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Downsample huge groups for KS / Mann-Whitney speed; stable via seed."""
    if x.size <= MAX_TEST_N:
        return x
    idx = rng.choice(x.size, size=MAX_TEST_N, replace=False)
    return x[idx]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Non-parametric effect size in [-1,1]; positive = x tends larger."""
    nx, ny = x.size, y.size
    if nx == 0 or ny == 0:
        return float("nan")
    U, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * U / (nx * ny) - 1.0)


def compare_continuous(x: np.ndarray, y: np.ndarray, rng: np.random.RandomState) -> dict:
    x_t, y_t = _capped(x, rng), _capped(y, rng)
    D, p = stats.ks_2samp(x_t, y_t)
    return {
        "n_elong": int(x.size),
        "n_nonelong": int(y.size),
        "tested_n": {"elong": int(x_t.size), "nonelong": int(y_t.size)},
        "ks_D": float(D),
        "ks_p": float(p),
        "cliffs_delta": cliffs_delta(x_t, y_t),
        "mean_elong": float(x.mean()),
        "mean_nonelong": float(y.mean()),
        "median_elong": float(np.median(x)),
        "median_nonelong": float(np.median(y)),
        "mean_diff": float(x.mean() - y.mean()),
        "median_diff": float(np.median(x) - np.median(y)),
    }


def compare_binary(z_elong: int, n_elong: int, z_non: int, n_non: int) -> dict:
    prop_e = z_elong / n_elong if n_elong else float("nan")
    prop_n = z_non / n_non if n_non else float("nan")
    table = [[int(z_elong), int(n_elong - z_elong)],
             [int(z_non), int(n_non - z_non)]]
    chi2, p, _, _ = stats.chi2_contingency(table)
    return {
        "n_elong": int(n_elong),
        "n_nonelong": int(n_non),
        "prop_elong": float(prop_e),
        "prop_nonelong": float(prop_n),
        "prop_diff": float(prop_e - prop_n),
        "chi2": float(chi2),
        "chi2_p": float(p),
    }


def ac_entropy(features_rest_pos: np.ndarray) -> np.ndarray:
    """Per-Gaussian energy entropy H = -sum p_j log p_j, p_j = c_j^2 / sum c_k^2."""
    sq = features_rest_pos ** 2
    p = sq / sq.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1)


def fit_pca(X: np.ndarray, n_components: int):
    """Center + SVD; returns (components [K,45], explained_ratio [K], mean [45])."""
    mean = X.mean(axis=0)
    Xc = X - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (S ** 2) / (Xc.shape[0] - 1)
    total = float((Xc ** 2).sum() / (Xc.shape[0] - 1))
    return Vt[:n_components], (ev[:n_components] / total), mean


# ------------------------------------------------------------------ #
#  Per-tau group comparison on one scene's data
# ------------------------------------------------------------------ #

def analyze_groups(a, opacity, ac_energy, ac_zero, sh_energies, entropy,
                   latent, tau, rng):
    elong = a >= tau
    non = ~elong
    n_e, n_n = int(elong.sum()), int(non.sum())
    out = {"n_elong": n_e, "n_nonelong": n_n}

    # opacity (all)
    out["opacity"] = compare_continuous(opacity[elong], opacity[non], rng)

    # AC zero (binary, all)
    out["ac_zero"] = compare_binary(
        int(ac_zero[elong].sum()), n_e,
        int(ac_zero[non].sum()), n_n,
    )

    # positive-AC subsets
    pos_e = elong & ~ac_zero
    pos_n = non & ~ac_zero
    if pos_e.any() and pos_n.any():
        out["ac_energy"] = compare_continuous(
            ac_energy[pos_e], ac_energy[pos_n], rng)
        out["ac_entropy"] = compare_continuous(
            entropy[pos_e], entropy[pos_n], rng)
        for name in [s[0] for s in SH_DEGREE_SLICES]:
            out[f"sh_{name}_energy"] = compare_continuous(
                sh_energies[name][pos_e], sh_energies[name][pos_n], rng)
        out["pca_latent"] = {}
        if latent is not None:
            for k in range(PCA_COMPONENTS):
                out["pca_latent"][f"pc_{k + 1}"] = compare_continuous(
                    latent[pos_e, k], latent[pos_n, k], rng)
    else:
        print("    WARNING: empty positive-AC group, skipping magnitude metrics")
    return out


# ------------------------------------------------------------------ #
#  Plotting (combined only)
# ------------------------------------------------------------------ #

def _ecdf(v):
    v = np.sort(v)
    return v, np.arange(1, v.size + 1) / v.size


def _plot_ecdf_panel(ax, x, y, xlabel, title):
    ex, ey = _ecdf(x)
    nx, ny = _ecdf(y)
    ax.plot(ex, ey, color="#c44e52", linewidth=1.5, label=f"elongated (n={x.size})")
    ax.plot(nx, ny, color="#4c72b0", linewidth=1.5, label=f"non-elongated (n={y.size})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ECDF")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)


def save_opacity_plot(comb, out_dir, tau):
    r = comb[f"tau_{tau:g}"]["opacity"]
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.clip(comb["_sample"]["opacity_elong"], 1e-8, None)
    y = np.clip(comb["_sample"]["opacity_non"], 1e-8, None)
    _plot_ecdf_panel(ax, x, y, "opacity",
                     f"Opacity: elongated (a>={tau:g}) vs non-elongated\n"
                     f"Cliff's delta={r['cliffs_delta']:+.3f}, KS D={r['ks_D']:.3f}")
    fig.tight_layout()
    fig.savefig(str(out_dir / f"opacity_group_compare.png"), dpi=160)
    plt.close(fig)


def save_zero_ac_plot(comb, out_dir, tau):
    r = comb[f"tau_{tau:g}"]["ac_zero"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    labels = ["elongated", "non-elongated"]
    props = [r["prop_elong"], r["prop_nonelong"]]
    bars = ax.bar(labels, props, color=["#c44e52", "#4c72b0"], alpha=0.85)
    ax.bar_label(bars, fmt="%.4f")
    ax.set_ylabel("P(AC=0)")
    ax.set_title(f"Zero-AC proportion (a>={tau:g})\n"
                 f"diff={r['prop_diff']:+.4f}, chi2 p={r['chi2_p']:.2e}")
    fig.tight_layout()
    fig.savefig(str(out_dir / "zero_ac_compare.png"), dpi=160)
    plt.close(fig)


def save_ac_energy_plot(comb, out_dir, tau):
    r = comb[f"tau_{tau:g}"]["ac_energy"]
    fig, ax = plt.subplots(figsize=(7, 5))
    _plot_ecdf_panel(ax, comb["_sample"]["ac_energy_elong"],
                     comb["_sample"]["ac_energy_non"],
                     "AC energy (AC>0)",
                     f"AC energy: elongated (a>={tau:g}) vs non-elongated\n"
                     f"Cliff's delta={r['cliffs_delta']:+.3f}, KS D={r['ks_D']:.3f}")
    fig.tight_layout()
    fig.savefig(str(out_dir / "ac_energy_group_compare.png"), dpi=160)
    plt.close(fig)


def save_sh_plot(comb, out_dir, tau):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, name in zip(axes, [s[0] for s in SH_DEGREE_SLICES]):
        r = comb[f"tau_{tau:g}"][f"sh_{name}_energy"]
        _plot_ecdf_panel(ax, comb["_sample"][f"sh_{name}_elong"],
                         comb["_sample"][f"sh_{name}_non"],
                         f"SH degree {name[1:]} energy",
                         f"SH {name[1:]} energy\nCliff's delta={r['cliffs_delta']:+.3f}")
    fig.suptitle(f"Per-SH-degree energy: elongated (a>={tau:g}) vs non-elongated", fontsize=12)
    fig.tight_layout()
    fig.savefig(str(out_dir / "sh_degree_energy_compare.png"), dpi=160)
    plt.close(fig)


def save_pca_plot(comb, out_dir, tau):
    r = comb[f"tau_{tau:g}"]["pca_latent"]
    pc_names = [f"PC{k + 1}" for k in range(PCA_COMPONENTS)]
    med_e = [r[f"pc_{k + 1}"]["median_elong"] for k in range(PCA_COMPONENTS)]
    med_n = [r[f"pc_{k + 1}"]["median_nonelong"] for k in range(PCA_COMPONENTS)]
    deltas = [r[f"pc_{k + 1}"]["cliffs_delta"] for k in range(PCA_COMPONENTS)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    xpos = np.arange(PCA_COMPONENTS)
    w = 0.35
    ax1.bar(xpos - w / 2, med_e, w, color="#c44e52", alpha=0.85, label="elongated median")
    ax1.bar(xpos + w / 2, med_n, w, color="#4c72b0", alpha=0.85, label="non-elongated median")
    ax1.set_ylabel("median latent")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(pc_names)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f"AC PCA latent (AC>0): elongated (a>={tau:g}) vs non-elongated")

    ax2.bar(xpos, deltas, 0.6, color="#55a868", alpha=0.85)
    ax2.axhline(0, color="k", linewidth=0.8)
    ax2.axhline(0.1, color="0.6", linestyle="--", linewidth=0.8)
    ax2.axhline(-0.1, color="0.6", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("Cliff's delta")
    ax2.set_xlabel("principal component")
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(pc_names)
    ax2.grid(True, alpha=0.3)
    ax2.set_title("Cliff's delta per PC (dashed = |0.1| threshold)")

    fig.tight_layout()
    fig.savefig(str(out_dir / "pca_latent_compare.png"), dpi=160)
    plt.close(fig)


def save_entropy_plot(comb, out_dir, tau):
    r = comb[f"tau_{tau:g}"]["ac_entropy"]
    fig, ax = plt.subplots(figsize=(7, 5))
    _plot_ecdf_panel(ax, comb["_sample"]["entropy_elong"],
                     comb["_sample"]["entropy_non"],
                     "AC energy entropy H",
                     f"AC coefficient entropy (AC>0): elongated (a>={tau:g}) vs non\n"
                     f"Cliff's delta={r['cliffs_delta']:+.3f}, KS D={r['ks_D']:.3f}")
    fig.tight_layout()
    fig.savefig(str(out_dir / "ac_entropy_compare.png"), dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

def build_parser():
    parser = argparse.ArgumentParser(
        description="Compare appearance distributions of elongated vs non-elongated Gaussians"
    )
    parser.add_argument("--scenes", type=str, default="train,truck,playroom,drjohnson")
    parser.add_argument("--model_root_tt", type=str, default="eval/tandt")
    parser.add_argument("--model_root_bl", type=str, default="eval/blending")
    parser.add_argument("--out_dir", type=str, default="outputs/elongated_group_compare")
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--taus", type=str, default="3,5,8",
                        help="Comma-separated elongation thresholds")
    parser.add_argument("--opacity_threshold", type=float, default=0.0,
                        help="Pre-filter opacity; 0 = no filter")
    return parser


def main():
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    taus = [float(t) for t in args.taus.split(",") if t.strip()]
    rng = np.random.RandomState(RNG_SEED)

    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
    summary = {
        "hypothesis": "P(A | a>=tau) != P(A | a<tau)",
        "taus": taus,
        "main_tau": MAIN_TAU,
        "opacity_threshold": args.opacity_threshold,
        "zero_ac_eps": AC_EPS,
        "pca": {"n_components": PCA_COMPONENTS, "sample_per_scene": PCA_SAMPLE},
        "test_cap_per_group": MAX_TEST_N,
        "note": "p-values are trivially significant at this scale; "
                "conclusions use Cliff's delta / KS D / proportion diff + "
                "cross-scene sign agreement",
        "scenes": {},
    }

    combined_agg = {  # per-scene aggregated arrays for pooled comparison
        "a": [], "opacity": [], "ac_energy": [], "ac_zero": [],
        "entropy": [], "sh_l1": [], "sh_l2": [], "sh_l3": [],
    }
    pca_pool = []  # pooled samples for combined PCA
    pca_pool_a = []
    pca_pool_zero = []
    per_scene_meta = {}

    for scene in scenes:
        print(f"\n=== Scene: {scene} ===")
        ply_path = resolve_ply_path(scene, Path(args.model_root_tt),
                                    Path(args.model_root_bl), args.iteration)
        if not ply_path.exists():
            print(f"  SKIP: PLY not found at {ply_path}")
            continue

        a, opacity, features_rest = load_ply_with_sh(ply_path)
        if args.opacity_threshold > 0:
            keep = opacity >= args.opacity_threshold
            a, opacity, features_rest = a[keep], opacity[keep], features_rest[keep]
            print(f"  Opacity filter {args.opacity_threshold}: {a.size} kept")

        ac_energy = np.linalg.norm(features_rest, axis=1)
        ac_zero = ac_energy <= AC_EPS
        ac_pos = ~ac_zero

        sh_energies = {
            name: np.linalg.norm(features_rest[:, s:e], axis=1)
            for name, s, e in SH_DEGREE_SLICES
        }
        entropy = np.full(a.shape, np.nan, dtype=np.float32)
        entropy[ac_pos] = ac_entropy(features_rest[ac_pos])

        # per-scene PCA on a sample of positive-AC Gaussians
        pos_idx = np.where(ac_pos)[0]
        sample = rng.choice(pos_idx, size=min(PCA_SAMPLE, pos_idx.size), replace=False)
        components, explained, pca_mean = fit_pca(
            features_rest[sample].astype(np.float64), PCA_COMPONENTS)
        latent = (features_rest.astype(np.float64) - pca_mean) @ components.T
        per_scene_meta[scene] = {
            "pca_explained_ratio": [float(v) for v in explained],
            "pca_sample": int(sample.size),
        }

        scene_res = {}
        for tau in taus:
            scene_res[f"tau_{tau:g}"] = analyze_groups(
                a, opacity, ac_energy, ac_zero, sh_energies, entropy,
                latent, tau, rng)
        summary["scenes"][scene] = scene_res

        # accumulate pooled data (float32 to bound memory)
        combined_agg["a"].append(a.astype(np.float32))
        combined_agg["opacity"].append(opacity.astype(np.float32))
        combined_agg["ac_energy"].append(ac_energy.astype(np.float32))
        combined_agg["ac_zero"].append(ac_zero)
        combined_agg["entropy"].append(entropy.astype(np.float32))
        for name in ["l1", "l2", "l3"]:
            combined_agg[f"sh_{name}"].append(sh_energies[name].astype(np.float32))
        pca_pool.append(features_rest[sample].astype(np.float32))
        pca_pool_a.append(a[sample].astype(np.float32))
        pca_pool_zero.append(ac_zero[sample])

        del features_rest, latent
        print(f"  Done: {a.size} Gaussians")

    if not combined_agg["a"]:
        print("No scenes processed; aborting.")
        return

    # ---- combined (pooled by gaussian) ----
    print("\n=== Combined (pooled) ===")
    c = {k: np.concatenate(v) for k, v in combined_agg.items()}
    n_total = c["a"].size
    print(f"  Total Gaussians: {n_total}")

    # combined PCA on pooled sample
    X_pool = np.concatenate(pca_pool, axis=0).astype(np.float64)
    components_c, explained_c, mean_c = fit_pca(X_pool, PCA_COMPONENTS)
    latent_c = (X_pool - mean_c) @ components_c.T
    combined_res = {}
    for tau in taus:
        combined_res[f"tau_{tau:g}"] = analyze_groups(
            c["a"], c["opacity"], c["ac_energy"], c["ac_zero"],
            {name: c[f"sh_{name}"] for name in ["l1", "l2", "l3"]},
            c["entropy"], None, tau, rng)
    summary["combined"] = combined_res
    summary["combined"]["pca_explained_ratio"] = [float(v) for v in explained_c]

    # combined PCA latent comparison on the pooled sample only (latent rows
    # align with the pooled sample, not with all Gaussians)
    a_pool = np.concatenate(pca_pool_a)
    zero_pool = np.concatenate(pca_pool_zero)
    for tau in taus:
        elong_p = a_pool >= tau
        non_p = ~elong_p
        pos_e_p = elong_p & ~zero_pool
        pos_n_p = non_p & ~zero_pool
        pc_res = {}
        for k in range(PCA_COMPONENTS):
            pc_res[f"pc_{k + 1}"] = compare_continuous(
                latent_c[pos_e_p, k], latent_c[pos_n_p, k], rng)
        combined_res[f"tau_{tau:g}"]["pca_latent"] = pc_res

    # ---- sample arrays for plotting (combined) ----
    plot_sample = {}
    for tau in taus:
        elong = c["a"] >= tau
        non = ~elong
        pos_e = elong & ~c["ac_zero"]
        pos_n = non & ~c["ac_zero"]
        tag = f"tau_{tau:g}"
        plot_sample[tag] = {}
        for grp, mask in [("elong", elong), ("non", non)]:
            plot_sample[tag][f"opacity_{grp}"] = c["opacity"][mask][:MAX_TEST_N]
            plot_sample[tag][f"ac_energy_{grp}"] = c["ac_energy"][mask][:MAX_TEST_N]
            plot_sample[tag][f"entropy_{grp}"] = c["entropy"][mask][:MAX_TEST_N]
            for name in ["l1", "l2", "l3"]:
                plot_sample[tag][f"sh_{name}_{grp}"] = c[f"sh_{name}"][mask][:MAX_TEST_N]
        plot_sample[tag]["ac_energy_elong"] = c["ac_energy"][pos_e][:MAX_TEST_N]
        plot_sample[tag]["ac_energy_non"] = c["ac_energy"][pos_n][:MAX_TEST_N]
        plot_sample[tag]["entropy_elong"] = c["entropy"][pos_e][:MAX_TEST_N]
        plot_sample[tag]["entropy_non"] = c["entropy"][pos_n][:MAX_TEST_N]
        for name in ["l1", "l2", "l3"]:
            plot_sample[tag][f"sh_{name}_elong"] = c[f"sh_{name}"][pos_e][:MAX_TEST_N]
            plot_sample[tag][f"sh_{name}_non"] = c[f"sh_{name}"][pos_n][:MAX_TEST_N]
    # plot samples are in-memory only (ndarrays); not written to JSON

    # ---- decision: effect size + cross-scene sign agreement ----
    metric_keys = ["opacity", "ac_zero", "ac_energy", "ac_entropy",
                   "sh_l1_energy", "sh_l2_energy", "sh_l3_energy",
                   *[f"pca_latent_pc_{k + 1}" for k in range(PCA_COMPONENTS)]]

    def _effect_of(scene_res, metric, tau):
        r = scene_res.get(f"tau_{tau:g}", {}).get(metric)
        if r is None:
            return None
        if metric == "ac_zero":
            return r["prop_diff"]
        return r.get("cliffs_delta")

    summary["decision"] = {}
    for tau in taus:
        dec = {}
        for metric in metric_keys:
            effs = [ _effect_of(sr, metric, tau)
                     for sr in summary["scenes"].values() ]
            effs = [e for e in effs if e is not None]
            if len(effs) < 2:
                continue
            mean_eff = float(np.mean(effs))
            agreement = float(max(
                np.mean(np.sign(effs) == 1), np.mean(np.sign(effs) == -1)))
            supported = abs(mean_eff) >= 0.1 and agreement >= 0.75
            dec[metric] = {
                "mean_effect": mean_eff,
                "effects_per_scene": effs,
                "sign_agreement": agreement,
                "supported": supported,
            }
        summary["decision"][f"tau_{tau:g}"] = dec

    # ---- plots (combined, main tau) ----
    if MAIN_TAU in taus:
        comb = {**summary["combined"], "_sample": plot_sample[f"tau_{MAIN_TAU:g}"]}
        save_opacity_plot(comb, out_dir, MAIN_TAU)
        save_zero_ac_plot(comb, out_dir, MAIN_TAU)
        save_ac_energy_plot(comb, out_dir, MAIN_TAU)
        save_sh_plot(comb, out_dir, MAIN_TAU)
        save_pca_plot(comb, out_dir, MAIN_TAU)
        save_entropy_plot(comb, out_dir, MAIN_TAU)
        print(f"  Saved 6 plots for main tau={MAIN_TAU:g}")

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {summary_path}")
    print(json.dumps(summary["decision"], indent=2))


if __name__ == "__main__":
    main()
