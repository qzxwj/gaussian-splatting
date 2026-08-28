#!/usr/bin/env python3
"""Measure HAC-protocol test FPS and storage for a trained 3DGS model.

Size_MB uses 59 floats x 4 bytes x N / 1e6, matching the uncompressed 3DGS
convention in results.tex. FPS skips the first 5 test views after synchronize.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except Exception:
    SPARSE_ADAM_AVAILABLE = False

FLOATS_PER_GAUSSIAN = 59


def measure_fps(views, gaussians, pipe, background, train_test_exp, separate_sh, warmup=5):
    if views is None or len(views) <= warmup:
        return None
    t_list = []
    with torch.no_grad():
        for view in tqdm(views, desc="Test FPS"):
            torch.cuda.synchronize()
            t0 = time.time()
            render(
                view, gaussians, pipe, background,
                use_trained_exp=train_test_exp, separate_sh=separate_sh,
            )
            torch.cuda.synchronize()
            t_list.append(time.time() - t0)
    return 1.0 / (sum(t_list[warmup:]) / float(len(t_list[warmup:])))


def main():
    parser = ArgumentParser(description="Official test FPS / size")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=int(args.iteration), shuffle=False)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    n = int(gaussians.get_xyz.shape[0])
    ply_path = os.path.join(
        dataset.model_path, "point_cloud",
        "iteration_{}".format(scene.loaded_iter), "point_cloud.ply",
    )
    ply_bytes = os.path.getsize(ply_path) if os.path.isfile(ply_path) else 0
    fps = measure_fps(
        scene.getTestCameras(), gaussians, pipe, background,
        dataset.train_test_exp, SPARSE_ADAM_AVAILABLE,
    )
    summary = {
        "iteration": int(scene.loaded_iter),
        "n_gaussians": n,
        "size_mb_59float": n * FLOATS_PER_GAUSSIAN * 4.0 / 1e6,
        "ply_mb": ply_bytes / 1e6,
        "FPS": None if fps is None else float(fps),
        "n_test_views": 0 if scene.getTestCameras() is None else len(scene.getTestCameras()),
    }
    out = os.path.join(dataset.model_path, "eval_fps.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Wrote", out)


if __name__ == "__main__":
    main()
