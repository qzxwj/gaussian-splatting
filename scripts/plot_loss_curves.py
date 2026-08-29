"""Plot loss curves in "raw (faint) + smoothed (bold)" style.

Usage:
    python scripts/plot_loss_curves.py \
        --csv outputs/dbscan_run/train_log.csv:dbscan:#3498db \
        [--csv <path>:<name>:<color>[:maxiter] ...] \
        --window 500 --out eval/loss_smooth.png

Each --csv entry is "path:name:color" with optional ":maxiter" to clip that
series to iteration <= maxiter (e.g. structure stage before QAT / ECVQ),
and an optional trailing linestyle (solid, dashed, dashdot, dotted, or
matplotlib codes -, --, -., :).
For every series the raw loss is drawn as a thin semi-transparent line and a
centered moving-average as a bold line.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

DEFAULT_COLORS = [
    PALETTE["blue_main"],
    PALETTE["green_3"],
    PALETTE["red_strong"],
    PALETTE["teal"],
    PALETTE["violet"],
    PALETTE["neutral"],
]


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.0
    use_tex: bool = False
    font_family: tuple = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style=None):
    style = style or FigureStyle()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": list(style.font_family),
        "font.size": style.font_size,
        "axes.titlesize": style.font_size,
        "axes.labelsize": style.font_size,
        "xtick.labelsize": style.font_size - 1,
        "ytick.labelsize": style.font_size - 1,
        "legend.fontsize": style.font_size - 1,
        "axes.linewidth": style.axes_linewidth,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": style.use_tex,
    })


def finalize_figure(fig, out_path, formats=None, dpi=300, close=True, pad=1.0):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if formats is None:
        ext = out_path.suffix.lstrip(".").lower()
        formats = [ext] if ext else ["png", "pdf"]
    fig.tight_layout(pad=pad)
    saved = []
    for fmt in formats:
        dest = out_path.with_suffix(f".{fmt}")
        fig.savefig(dest, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        saved.append(dest)
        print("saved", dest)
    if close:
        plt.close(fig)
    return saved


def smooth(y, w):
    """Centered moving average with edge padding (pure numpy)."""
    y = np.asarray(y, dtype=np.float64)
    if w <= 1:
        return y
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    k = np.ones(w) / w
    return np.convolve(yp, k, mode="valid")[: len(y)]


def ema(y, a):
    """Exponential moving average (alternative smoother)."""
    y = np.asarray(y, dtype=np.float64)
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = a * y[i] + (1 - a) * out[i - 1]
    return out


def _get(row, *names):
    for nm in names:
        v = row.get(nm)
        if v not in (None, ""):
            return v
    return None


def read_csv(path, max_iter=None):
    it, loss, l1, n, psnr = [], [], [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            it_i = int(row["iteration"])
            if max_iter is not None and it_i > max_iter:
                continue
            it.append(it_i)
            loss.append(float(row["loss"]))
            l1.append(float(row.get("l1_loss", row.get("L1", "0.0"))))
            # Support both 'num_gaussians' (baseline) and 'n_gaussians' (change-splatting)
            gaussians_col = _get(row, "num_gaussians", "n_gaussians", "N")
            n.append(int(float(gaussians_col)) if gaussians_col is not None else 0)
            pv = _get(row, "psnr")
            psnr.append(float(pv) if pv is not None else float("nan"))
    return np.array(it), np.array(loss), np.array(l1), np.array(n), np.array(psnr)


_LINESTYLES = {"solid", "dashed", "dashdot", "dotted", "-", "--", "-.", ":"}


def parse_entry(s):
    """Parse path:name[:color[:maxiter[:linestyle]]].

    Color, maxiter, and linestyle are optional. maxiter is a trailing integer
    (iteration inclusive upper bound). rsplit is used so absolute Unix paths
    keep their colons.
    """
    max_iter = None
    linestyle = "solid"
    rest = s
    tail = rest.rsplit(":", 1)
    if len(tail) == 2 and tail[1] in _LINESTYLES:
        linestyle = "--" if tail[1] == "dashed" else (
            "-." if tail[1] == "dashdot" else (
                ":" if tail[1] == "dotted" else (
                    "-" if tail[1] == "solid" else tail[1]
                )
            )
        )
        rest = tail[0]
    tail = rest.rsplit(":", 1)
    if len(tail) == 2 and tail[1].isdigit():
        max_iter = int(tail[1])
        rest = tail[0]
    if rest.count(":") >= 2:
        path, name, color = rest.rsplit(":", 2)
        return path, name, color, max_iter, linestyle
    if ":" in rest:
        path, name = rest.rsplit(":", 1)
        return path, name, None, max_iter, linestyle
    return rest, "series", None, max_iter, linestyle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True,
                    help="path:name:color[:maxiter] (repeatable)")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--out", default="loss_smooth.png")
    ap.add_argument("--formats", nargs="+", default=None,
                    help="output formats, default: suffix of --out plus pdf")
    args = ap.parse_args()

    apply_publication_style(FigureStyle(font_size=16, axes_linewidth=2))
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    ax_loss, ax_n, ax_psnr = axes
    any_psnr = False
    for i, entry in enumerate(args.csv):
        path, name, color, max_iter, linestyle = parse_entry(entry)
        if color is None:
            color = DEFAULT_COLORS[i % len(DEFAULT_COLORS)]
        it, loss, l1_loss, n, psnr = read_csv(path, max_iter=max_iter)
        if len(it) == 0:
            raise SystemExit(f"no rows in {path}" + (f" with iteration<={max_iter}" if max_iter is not None else ""))

        has_loss = not np.all(np.isnan(loss))
        if has_loss:
            ax_loss.plot(it, loss, color=color, alpha=0.25, lw=0.6, linestyle=linestyle)
            y_loss = smooth(loss, args.window) if len(it) >= args.window else loss
            ax_loss.plot(it, y_loss, color=color, lw=2.0, label=name, linestyle=linestyle)

        n_kw = dict(color=color, lw=1.5, label=name, linestyle=linestyle)
        if len(it) <= 8:
            n_kw.update(marker="o", ms=5)
        ax_n.plot(it, n, **n_kw)

        if not np.all(np.isnan(psnr)):
            any_psnr = True
            ax_psnr.plot(it, psnr, color=color, alpha=0.25, lw=0.6, linestyle=linestyle)
            y_psnr = smooth(psnr, args.window) if len(it) >= args.window else psnr
            ax_psnr.plot(it, y_psnr, color=color, lw=2.0, label=name, linestyle=linestyle)

    ax_loss.set_xlabel("iteration")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Training loss (raw faint + smoothed bold)")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend()
    ax_n.set_xlabel("iteration")
    ax_n.set_ylabel("N gaussians")
    ax_n.set_title("Number of Gaussians")
    ax_n.grid(alpha=0.3)
    ax_n.legend()
    ax_psnr.set_xlabel("iteration")
    ax_psnr.set_ylabel("PSNR (train view)")
    ax_psnr.set_title("PSNR vs iteration")
    ax_psnr.grid(alpha=0.3)
    if any_psnr:
        ax_psnr.legend()

    formats = args.formats
    if formats is None:
        ext = Path(args.out).suffix.lstrip(".").lower()
        formats = [ext, "pdf"] if ext and ext != "pdf" else ["png", "pdf"]
    finalize_figure(fig, args.out, formats=formats, dpi=300, pad=1.0)


if __name__ == "__main__":
    main()
