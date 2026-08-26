"""Plot loss curves in "raw (faint) + smoothed (bold)" style.

Usage:
    python scripts/plot_loss_curves.py \
        --csv outputs/dbscan_run/train_log.csv:dbscan:#3498db \
        [--csv <path>:<name>:<color> ...] \
        --window 500 --out eval/loss_smooth.png

Each --csv entry is "path:name:color". For every series the raw loss is drawn
as a thin semi-transparent line and a centered moving-average as a bold line.
"""
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def read_csv(path):
    it, loss, l1, n, psnr = [], [], [], [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            it.append(int(row["iteration"]))
            loss.append(float(row["loss"]))
            l1.append(float(row.get("l1_loss", row.get("L1", "0.0"))))
            # Support both 'num_gaussians' (baseline) and 'n_gaussians' (change-splatting)
            gaussians_col = _get(row, "num_gaussians", "n_gaussians", "N")
            n.append(int(gaussians_col) if gaussians_col is not None else 0)
            pv = _get(row, "psnr")
            psnr.append(float(pv) if pv is not None else float("nan"))
    return np.array(it), np.array(loss), np.array(l1), np.array(n), np.array(psnr)


def parse_entry(s):
    # path:name:color  (color optional)
    parts = s.split(":")
    # color contains ':' only if hex like #3498db (no colon) -> safe
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], None
    return parts[0], "series", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="append", required=True,
                    help="path:name:color (repeatable)")
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--out", default="loss_smooth.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    ax_loss, ax_n, ax_psnr = axes
    default_colors = ["#3498db", "#e67e22", "#2ecc71", "#9b59b6"]
    any_psnr = False
    for i, entry in enumerate(args.csv):
        path, name, color = parse_entry(entry)
        if color is None:
            color = default_colors[i % len(default_colors)]
        it, loss, l1_loss, n, psnr = read_csv(path)

        # left: loss (raw faint + smooth bold)
        ax_loss.plot(it, loss, color=color, alpha=0.25, lw=0.6)
        ax_loss.plot(it, smooth(loss, args.window), color=color, lw=2.0,
                     label=name)

        # middle: number of gaussians
        ax_n.plot(it, n, color=color, lw=1.5, label=name)

        # right: psnr (raw faint + smooth bold) if present
        if not np.all(np.isnan(psnr)):
            any_psnr = True
            ax_psnr.plot(it, psnr, color=color, alpha=0.25, lw=0.6)
            ax_psnr.plot(it, smooth(psnr, args.window), color=color, lw=2.0,
                         label=name)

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
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print("saved", args.out)


if __name__ == "__main__":
    main()
