#!/usr/bin/env python3
"""Paper figure: rendered view, per-pixel L1 error, and Gaussian centers.

One column per method. Top row is the method's rendered image.
Loads a single COLMAP camera via loadCam; does not construct Scene.
Non-ply methods can be passed with --precomputed dir:label.
"""
from __future__ import annotations

import argparse
import os
import sys
from argparse import Namespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _bind_gpu():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--gpu", type=int, default=6)
    args, _ = pre.parse_known_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    return args.gpu


if __name__ == "__main__":
    _bind_gpu()

import numpy as np
import torch
from matplotlib import use as mpl_use

mpl_use("Agg")
import matplotlib.pyplot as plt

from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import loadCam
from utils.graphics_utils import fov2focal
from utils.system_utils import searchForMaxIteration
from gaussian_renderer import render


def find_ply(model_path, iteration):
    pc_dir = os.path.join(model_path, "point_cloud")
    if not os.path.isdir(pc_dir):
        raise FileNotFoundError("No point_cloud directory under {}".format(model_path))
    if iteration < 0:
        iteration = searchForMaxIteration(pc_dir)
    ply = os.path.join(pc_dir, "iteration_{}".format(iteration), "point_cloud.ply")
    if not os.path.isfile(ply):
        raise FileNotFoundError("Missing checkpoint: {}".format(ply))
    return ply, iteration


def load_one_camera(source_path, images, camera_idx, image_name, resolution):
    scene_info = readColmapSceneInfo(
        source_path, images, "", eval=True, train_test_exp=False
    )
    cams = list(scene_info.test_cameras) or list(scene_info.train_cameras)
    if not cams:
        raise RuntimeError("No cameras found under {}".format(source_path))
    if image_name:
        match = [c for c in cams if c.image_name == image_name or c.image_name.startswith(image_name)]
        if not match:
            names = ", ".join(c.image_name for c in cams[:8])
            raise ValueError(
                "image_name {} not in test/train cameras. First names: {}".format(
                    image_name, names
                )
            )
        cam_info = match[0]
    else:
        cam_info = cams[camera_idx % len(cams)]

    cam_args = Namespace(
        resolution=resolution,
        data_device="cpu",
        white_background=False,
        train_test_exp=False,
    )
    cam = loadCam(cam_args, 0, cam_info, 1.0, scene_info.is_nerf_synthetic, cam_info.is_test)
    return cam


def make_pipe():
    return Namespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        debug=False,
        antialiasing=False,
    )


def render_view(cam, gaussians, pipe, bg):
    with torch.no_grad():
        out = render(cam, gaussians, pipe, bg, use_trained_exp=False)
    rendered = out["render"].detach().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
    return rendered


def gt_image(cam):
    gt = cam.original_image.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(gt, 0.0, 1.0)


def l1_error(rendered, gt):
    if rendered.shape[:2] != gt.shape[:2]:
        raise ValueError(
            "Render {} and GT {} spatial size mismatch".format(rendered.shape, gt.shape)
        )
    return np.abs(rendered.astype(np.float32) - gt.astype(np.float32)).mean(axis=2)


def psnr_np(rendered, gt):
    mse = np.mean((rendered.astype(np.float64) - gt.astype(np.float64)) ** 2)
    return float(-10.0 * np.log10(mse + 1e-16))


def rasterize_centers(xyz, cam):
    """Project Gaussian means with the same W2C the rasterizer uses, then stamp pixels."""
    H = int(cam.image_height)
    W = int(cam.image_width)
    xyz_t = torch.as_tensor(xyz, dtype=torch.float32, device=cam.world_view_transform.device)
    ones = torch.ones((xyz_t.shape[0], 1), dtype=xyz_t.dtype, device=xyz_t.device)
    xyz_h = torch.cat([xyz_t, ones], dim=1)
    xyz_cam = xyz_h @ cam.world_view_transform
    x, y, z = xyz_cam[:, 0], xyz_cam[:, 1], xyz_cam[:, 2]
    valid = z > 1e-6
    fx = fov2focal(float(cam.FoVx), W)
    fy = fov2focal(float(cam.FoVy), H)
    u = fx * x[valid] / z[valid] + 0.5 * W
    v = fy * y[valid] / z[valid] + 0.5 * H
    ui = torch.round(u).to(torch.int64)
    vi = torch.round(v).to(torch.int64)
    in_img = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui = ui[in_img]
    vi = vi[in_img]
    canvas = np.ones((H, W), dtype=np.float32)
    if ui.numel() > 0:
        canvas[vi.cpu().numpy(), ui.cpu().numpy()] = 0.0
    return canvas, int(ui.numel())


def _split_spec(spec, default_label):
    if ":" in spec:
        path, label = spec.rsplit(":", 1)
        return path, label
    return spec, default_label


def load_precomputed_render(dump_dir):
    npy = os.path.join(dump_dir, "render.npy")
    png = os.path.join(dump_dir, "render.png")
    if os.path.isfile(npy):
        rendered = np.load(npy)
    elif os.path.isfile(png):
        from PIL import Image

        rendered = np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 255.0
    else:
        raise FileNotFoundError("No render.npy or render.png under {}".format(dump_dir))
    return np.clip(rendered.astype(np.float32), 0.0, 1.0)


def evaluate_precomputed(name, dump_dir, cam, gt):
    print("[eval] {} <- {}".format(name, dump_dir))
    rendered = load_precomputed_render(dump_dir)
    xyz_path = os.path.join(dump_dir, "xyz.npy")
    if not os.path.isfile(xyz_path):
        raise FileNotFoundError("Missing xyz.npy under {}".format(dump_dir))
    xyz = np.load(xyz_path)
    if rendered.shape[:2] != gt.shape[:2]:
        raise ValueError(
            "Precomputed render {} and GT {} spatial size mismatch".format(
                rendered.shape, gt.shape
            )
        )
    err = l1_error(rendered, gt)
    psnr = psnr_np(rendered, gt)
    n_total = int(xyz.shape[0])
    centers, n_vis = rasterize_centers(xyz, cam)
    print(
        "[eval] {}  N={:,}  visible={:,}  PSNR={:.2f} dB".format(
            name, n_total, n_vis, psnr
        )
    )
    return {
        "name": name,
        "rendered": rendered,
        "error": err,
        "centers": centers,
        "psnr": psnr,
        "n_total": n_total,
        "n_visible": n_vis,
    }


def evaluate_model(name, ply_path, cam, pipe, bg, gt):
    print("[eval] {} <- {}".format(name, ply_path))
    gaussians = GaussianModel(3)
    gaussians.load_ply(ply_path)
    n_total = int(gaussians.get_xyz.shape[0])
    rendered = render_view(cam, gaussians, pipe, bg)
    err = l1_error(rendered, gt)
    psnr = psnr_np(rendered, gt)
    xyz = gaussians.get_xyz.detach()
    centers, n_vis = rasterize_centers(xyz, cam)
    print(
        "[eval] {}  N={:,}  visible={:,}  PSNR={:.2f} dB".format(
            name, n_total, n_vis, psnr
        )
    )
    del gaussians
    torch.cuda.empty_cache()
    return {
        "name": name,
        "rendered": rendered,
        "error": err,
        "centers": centers,
        "psnr": psnr,
        "n_total": n_total,
        "n_visible": n_vis,
    }


def apply_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def overlay(ax, text):
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="white",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.55, edgecolor="none"),
    )


def _show_aligned(ax, img, **kwargs):
    """Same pixel grid, aspect, and limits on every panel so columns/rows register."""
    h, w = img.shape[:2]
    handle = ax.imshow(
        img,
        origin="upper",
        extent=(0, w, h, 0),
        interpolation="nearest",
        **kwargs,
    )
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_axis_off()
    return handle


def draw_figure(gt, image_name, methods, vmax, out_stem):
    apply_style()
    n = len(methods)
    h, w = gt.shape[:2]
    col_w = 4.8
    fig_w = col_w * n + 0.72
    fig_h = col_w * (h / float(w)) * 3 + 0.55
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        3,
        n + 1,
        width_ratios=[1] * n + [0.045],
        height_ratios=[1, 1, 1],
        wspace=0.04,
        hspace=0.08,
        left=0.02,
        right=0.96,
        top=0.94,
        bottom=0.03,
    )

    im = None
    for j, (title, res) in enumerate(methods):
        ax_g = fig.add_subplot(gs[0, j])
        ax_e = fig.add_subplot(gs[1, j])
        ax_c = fig.add_subplot(gs[2, j])
        _show_aligned(ax_g, res["rendered"])
        im = _show_aligned(ax_e, res["error"], cmap="magma", vmin=0.0, vmax=vmax)
        _show_aligned(ax_c, res["centers"], cmap="gray", vmin=0.0, vmax=1.0)
        ax_g.set_title(title, fontweight="bold", pad=8, fontsize=11 if n >= 3 else 12)
        overlay(ax_g, image_name)
        overlay(ax_e, "PSNR  {:.2f} dB".format(res["psnr"]))
        overlay(
            ax_c,
            "# Gaussians  {:,}\nvisible  {:,}".format(res["n_total"], res["n_visible"]),
        )

    cax = fig.add_subplot(gs[1, n])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("L1 error")

    os.makedirs(os.path.dirname(out_stem), exist_ok=True)
    png = out_stem + ".png"
    fig.savefig(png, dpi=300, pad_inches=0.04)
    plt.close(fig)
    return png


def parse_args():
    p = argparse.ArgumentParser(description="Paper GT / error / Gaussian-center comparison")
    p.add_argument(
        "--baseline_model",
        type=str,
        default="/home/lsh/Data/xwj/gaussian-splatting/outputs/tandt/train_seed0",
    )
    p.add_argument(
        "--ours_model",
        action="append",
        default=[],
        help="Extra model as path or path:label. Repeatable.",
    )
    p.add_argument(
        "--precomputed",
        action="append",
        default=[],
        help="Non-ply method dump as dir or dir:label. Expects render.npy and xyz.npy.",
    )
    p.add_argument(
        "--source_path",
        type=str,
        default="/home/lsh/Data/xwj/data/tandt/train",
    )
    p.add_argument("--images", type=str, default="images")
    p.add_argument("--iteration", type=int, default=-1)
    p.add_argument("--camera_idx", type=int, default=0)
    p.add_argument("--image_name", type=str, default="")
    p.add_argument("--resolution", type=int, default=-1)
    p.add_argument("--gpu", type=int, default=6)
    p.add_argument(
        "--out",
        type=str,
        default="/home/lsh/Data/xwj/change-splatting/results/paper_viz/error_centers_comparison",
    )
    return p.parse_args()


def main():
    args = parse_args()
    print("CUDA_VISIBLE_DEVICES={}".format(os.environ.get("CUDA_VISIBLE_DEVICES")))
    print("cuda device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    baseline_ply, b_iter = find_ply(args.baseline_model, args.iteration)
    print("[ckpt] baseline iter {}  {}".format(b_iter, baseline_ply))

    extra = []
    for i, spec in enumerate(args.ours_model):
        path, label = _split_spec(spec, "+grouping+RPS" if i == 0 else "ours{}".format(i + 1))
        ply, it = find_ply(path, args.iteration)
        print("[ckpt] {} iter {}  {}".format(label, it, ply))
        extra.append((label, ply))

    precomputed = []
    for i, spec in enumerate(args.precomputed):
        path, label = _split_spec(spec, "precomputed{}".format(i + 1))
        if not os.path.isdir(path):
            raise FileNotFoundError("precomputed dir missing: {}".format(path))
        print("[ckpt] {} precomputed {}".format(label, path))
        precomputed.append((label, path))

    cam = load_one_camera(
        args.source_path, args.images, args.camera_idx, args.image_name, args.resolution
    )
    print(
        "[cam] {}  {}x{}  FoV={:.3f}x{:.3f}".format(
            cam.image_name, cam.image_width, cam.image_height, cam.FoVx, cam.FoVy
        )
    )

    gt = gt_image(cam)
    pipe = make_pipe()
    bg = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")

    methods = [("baseline", evaluate_model("baseline", baseline_ply, cam, pipe, bg, gt))]
    for label, ply in extra:
        methods.append((label, evaluate_model(label, ply, cam, pipe, bg, gt)))
    for label, dump_dir in precomputed:
        methods.append((label, evaluate_precomputed(label, dump_dir, cam, gt)))

    vmax = max(float(np.percentile(res["error"], 99)) for _, res in methods)
    vmax = max(vmax, 1e-6)
    print("[plot] error vmax (99th pct) = {:.4f}".format(vmax))

    png = draw_figure(gt, cam.image_name, methods, vmax, args.out)
    print("saved", png)


if __name__ == "__main__":
    main()
