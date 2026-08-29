#!/usr/bin/env python3
"""Summarize CRGS1 compression_eval.json files from a four-scene launch."""

import argparse
import json
import os
import sys


SCENES = ("train", "truck", "drjohnson", "playroom")


def load_codec(run_dir):
    path = os.path.join(run_dir, "compression_eval.json")
    if not os.path.isfile(path):
        return None, path
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle), path


def row_from_codec(scene, run_dir, codec):
    proxy = codec.get("proxy_metrics") or {}
    return {
        "scene": scene,
        "run_dir": run_dir,
        "n_gaussians": codec.get("n_gaussians"),
        "bitstream_bytes": codec.get("bitstream_bytes"),
        "bitstream_mb": codec.get("bitstream_mb"),
        "PSNR": codec.get("PSNR"),
        "SSIM": codec.get("SSIM"),
        "LPIPS": codec.get("LPIPS"),
        "proxy_PSNR": proxy.get("PSNR"),
        "proxy_decoded_psnr_delta": codec.get("proxy_decoded_psnr_delta"),
        "geometry_model": codec.get("geometry_model"),
        "appearance_model": codec.get("appearance_model"),
        "method": codec.get("method"),
        "test_views": codec.get("test_views"),
    }


def format_table(rows):
    headers = [
        "scene", "N", "MB", "PSNR", "SSIM", "LPIPS",
        "dPSNR_proxy", "geometry", "color",
    ]
    lines = ["\t".join(headers)]
    for row in rows:
        mb = row.get("bitstream_mb")
        mb_s = "{:.3f}".format(mb) if isinstance(mb, (int, float)) else ""
        psnr = row.get("PSNR")
        ssim = row.get("SSIM")
        lpips = row.get("LPIPS")
        delta = row.get("proxy_decoded_psnr_delta")
        lines.append("\t".join([
            str(row.get("scene") or ""),
            str(row.get("n_gaussians") or ""),
            mb_s,
            "{:.4f}".format(psnr) if isinstance(psnr, (int, float)) else "",
            "{:.4f}".format(ssim) if isinstance(ssim, (int, float)) else "",
            "{:.4f}".format(lpips) if isinstance(lpips, (int, float)) else "",
            "{:.6f}".format(delta) if isinstance(delta, (int, float)) else "",
            str(row.get("geometry_model") or ""),
            str(row.get("appearance_model") or ""),
        ]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "launch_json",
        nargs="?",
        default="outputs/four_scene_causal_residual_launch.json",
    )
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    with open(args.launch_json, "r", encoding="utf-8") as handle:
        launch = json.load(handle)

    rows = []
    missing = []
    for scene in SCENES:
        info = launch.get(scene) or {}
        run_dir = info.get("run_dir")
        if not run_dir:
            missing.append((scene, "no run_dir in launch.json"))
            continue
        codec, path = load_codec(run_dir)
        if codec is None:
            missing.append((scene, path))
            continue
        rows.append(row_from_codec(scene, run_dir, codec))

    payload = {
        "launch_json": os.path.abspath(args.launch_json),
        "complete": len(missing) == 0,
        "missing": [{"scene": scene, "path": path} for scene, path in missing],
        "rows": rows,
    }
    text = format_table(rows)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
    print(text)
    if missing:
        print("missing:", file=sys.stderr)
        for scene, path in missing:
            print("  {}  {}".format(scene, path), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
