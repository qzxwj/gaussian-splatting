#!/usr/bin/env python3
"""Compare official test metrics of four change-splatting scenes with results.tex.

Baselines: 3DGS, RDO-Gaussian (highrate), LocoGS.
Does not invent numbers; skips a scene if results.json is missing.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_tandt_rr_qat import (
    extract_labeled_table,
    load_tex_baselines,
    metrics_from_five,
    parse_table_rows,
)

DEFAULT_TEX = "/home/lsh/Data/xwj/results/results.tex"
DEFAULT_MODELS = {
    "train": os.path.join(ROOT, "outputs", "tandt_train_three_axis_gpu7_20260828_001107"),
    "truck": os.path.join(ROOT, "outputs", "tandt_truck_three_axis_gpu0_20260827_234443"),
    "drjohnson": os.path.join(ROOT, "outputs", "blending_drjohnson_three_axis_gpu0_20260827_225659"),
    "playroom": os.path.join(ROOT, "outputs", "blending_playroom_three_axis_gpu0_20260827_232156"),
}
BASELINE_NAMES = ("3DGS", "RDO-Gaussian (highrate)", "LocoGS")


def load_ours(model_dir: str):
    results_path = os.path.join(model_dir, "results.json")
    fps_path = os.path.join(model_dir, "eval_fps.json")
    if not os.path.isfile(results_path):
        return None
    with open(results_path, "r", encoding="utf-8") as handle:
        results = json.load(handle)
    block = results.get("ours_30000")
    if block is None:
        ours_keys = sorted(k for k in results if str(k).startswith("ours_"))
        block = results[ours_keys[-1]] if ours_keys else None
    if not isinstance(block, dict):
        return None
    fps_data = {}
    if os.path.isfile(fps_path):
        with open(fps_path, "r", encoding="utf-8") as handle:
            fps_data = json.load(handle)
    return {
        "PSNR": float(block["PSNR"]),
        "SSIM": float(block["SSIM"]),
        "LPIPS": float(block["LPIPS"]),
        "Size_MB": fps_data.get("size_mb_59float"),
        "FPS": fps_data.get("FPS"),
        "n_gaussians": fps_data.get("n_gaussians"),
        "ply_mb": fps_data.get("ply_mb"),
        "path": model_dir,
    }


def load_db_tex(tex_path: str):
    with open(tex_path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    rows = parse_table_rows(extract_labeled_table(tex, "tab:db_full"), 10)
    per_scene = {}
    for name, nums in rows:
        per_scene[name] = {
            "drjohnson": metrics_from_five(nums[0:5]),
            "playroom": metrics_from_five(nums[5:10]),
        }
    return per_scene


def fmt(value, digits=2):
    if value is None:
        return ""
    return "{:.{n}f}".format(float(value), n=digits)


def delta(ours, baseline, key):
    if ours.get(key) is None or baseline.get(key) is None:
        return None
    return float(ours[key]) - float(baseline[key])


def mean_pair(a, b):
    out = {}
    for key in ("PSNR", "SSIM", "LPIPS", "Size_MB", "FPS"):
        if a.get(key) is None or b.get(key) is None:
            out[key] = None
        else:
            out[key] = 0.5 * (float(a[key]) + float(b[key]))
    return out


def pick(table, name):
    if name in table:
        return name, table[name]
    for key in table:
        if key == name or key.startswith(name + " "):
            return key, table[key]
    return None, None


def write_csv(path, ours, tandt_tex, db_tex, tandt_avg, db_avg):
    fields = [
        "scope", "method", "PSNR", "SSIM", "LPIPS", "Size_MB", "FPS",
        "ours_PSNR", "ours_SSIM", "ours_LPIPS", "ours_Size_MB", "ours_FPS",
        "d_PSNR", "d_SSIM", "d_LPIPS", "d_Size_MB", "d_FPS",
    ]
    rows = []

    def add(scope, method, baseline, ours_m):
        row = {
            "scope": scope,
            "method": method,
            "PSNR": fmt(baseline["PSNR"] if baseline else ours_m.get("PSNR"), 2),
            "SSIM": fmt(baseline["SSIM"] if baseline else ours_m.get("SSIM"), 3),
            "LPIPS": fmt(baseline["LPIPS"] if baseline else ours_m.get("LPIPS"), 3),
            "Size_MB": fmt(baseline["Size_MB"] if baseline else ours_m.get("Size_MB"), 2),
            "FPS": fmt(baseline["FPS"] if baseline else ours_m.get("FPS"), 1),
            "ours_PSNR": fmt(ours_m.get("PSNR"), 2),
            "ours_SSIM": fmt(ours_m.get("SSIM"), 3),
            "ours_LPIPS": fmt(ours_m.get("LPIPS"), 3),
            "ours_Size_MB": fmt(ours_m.get("Size_MB"), 2),
            "ours_FPS": fmt(ours_m.get("FPS"), 1),
            "d_PSNR": fmt(delta(ours_m, baseline, "PSNR"), 2) if baseline else "0",
            "d_SSIM": fmt(delta(ours_m, baseline, "SSIM"), 3) if baseline else "0",
            "d_LPIPS": fmt(delta(ours_m, baseline, "LPIPS"), 3) if baseline else "0",
            "d_Size_MB": fmt(delta(ours_m, baseline, "Size_MB"), 2) if baseline else "0",
            "d_FPS": fmt(delta(ours_m, baseline, "FPS"), 1) if baseline else "0",
        }
        if method == "Ours":
            row["PSNR"] = row["ours_PSNR"]
            row["SSIM"] = row["ours_SSIM"]
            row["LPIPS"] = row["ours_LPIPS"]
            row["Size_MB"] = row["ours_Size_MB"]
            row["FPS"] = row["ours_FPS"]
        rows.append(row)

    for scene in ("train", "truck", "drjohnson", "playroom"):
        if scene not in ours:
            continue
        add(scene, "Ours", None, ours[scene])
        src = tandt_tex if scene in ("train", "truck") else db_tex
        for bname in BASELINE_NAMES:
            key, block = pick(src, bname)
            if block is None:
                continue
            add(scene, key, block[scene], ours[scene])

    if "train" in ours and "truck" in ours:
        ours_t = mean_pair(ours["train"], ours["truck"])
        add("T&T mean", "Ours", None, ours_t)
        for bname in BASELINE_NAMES:
            key, block = pick(tandt_avg, bname)
            if block is None:
                continue
            add("T&T mean", key, block, ours_t)
    if "drjohnson" in ours and "playroom" in ours:
        ours_d = mean_pair(ours["drjohnson"], ours["playroom"])
        add("DB mean", "Ours", None, ours_d)
        for bname in BASELINE_NAMES:
            key, block = pick(db_avg, bname)
            if block is None:
                continue
            add("DB mean", key, block, ours_d)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_avg_both(tex_path: str):
    with open(tex_path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    rows = parse_table_rows(extract_labeled_table(tex, "tab:comparison_tandt_db"), 10)
    tandt, db = {}, {}
    for name, nums in rows:
        tandt[name] = metrics_from_five(nums[0:5])
        db[name] = metrics_from_five(nums[5:10])
    return tandt, db


def write_md(path, ours, tandt_tex, db_tex, tandt_avg, db_avg):
    lines = []
    lines.append("# 四场景官方测试 vs 3DGS / RDO-Gaussian / LocoGS")
    lines.append("")
    lines.append("数字来自 `render.py` + `metrics.py` 的 test split，不是训练日志里的单视角 PSNR。体积按 59 个 float、每高斯 4 字节、再除以 10^6，与 `results.tex` 中未压缩 3DGS 的记法一致。FPS 按 HAC 协议：cuda.synchronize，丢掉前 5 个 test 视角。RDO-Gaussian 取 highrate。")
    lines.append("")

    def row_line(name, m):
        return "| {} | {} | {} | {} | {} | {} |".format(
            name,
            fmt(m.get("PSNR"), 2),
            fmt(m.get("SSIM"), 3),
            fmt(m.get("LPIPS"), 3),
            fmt(m.get("Size_MB"), 2),
            fmt(m.get("FPS"), 1),
        )

    def scene_table(title, scene, tex_table):
        if scene not in ours:
            lines.append("## {}：缺少 results.json".format(title))
            lines.append("")
            return
        lines.append("## {}".format(title))
        lines.append("")
        n = ours[scene].get("n_gaussians")
        if n is not None:
            lines.append("Ours：N={}，PLY {:.2f} MB。".format(int(n), float(ours[scene].get("ply_mb") or 0)))
            lines.append("")
        lines.append("| Method | PSNR | SSIM | LPIPS | Size (MB) | FPS |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(row_line("Ours", ours[scene]))
        for bname in BASELINE_NAMES:
            key, block = pick(tex_table, bname)
            if block is None:
                continue
            lines.append(row_line(key, block[scene]))
        gs_name, gs = pick(tex_table, "3DGS")
        if gs is not None:
            dpsnr = delta(ours[scene], gs[scene], "PSNR")
            dsize = delta(ours[scene], gs[scene], "Size_MB")
            lines.append("")
            lines.append(
                "相对 3DGS：PSNR {:+.2f} dB，体积 {:+.2f} MB。".format(
                    0.0 if dpsnr is None else dpsnr,
                    0.0 if dsize is None else dsize,
                )
            )
        lines.append("")

    scene_table("Tanks and Temples / train", "train", tandt_tex)
    scene_table("Tanks and Temples / truck", "truck", tandt_tex)
    scene_table("Deep Blending / drjohnson", "drjohnson", db_tex)
    scene_table("Deep Blending / playroom", "playroom", db_tex)

    if "train" in ours and "truck" in ours:
        lines.append("## T&T 两场景平均")
        lines.append("")
        ours_t = mean_pair(ours["train"], ours["truck"])
        lines.append("| Method | PSNR | SSIM | LPIPS | Size (MB) | FPS |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(row_line("Ours", ours_t))
        for bname in BASELINE_NAMES:
            key, block = pick(tandt_avg, bname)
            if block is None:
                continue
            lines.append(row_line(key, block))
        lines.append("")
    if "drjohnson" in ours and "playroom" in ours:
        lines.append("## Deep Blending 两场景平均")
        lines.append("")
        ours_d = mean_pair(ours["drjohnson"], ours["playroom"])
        lines.append("| Method | PSNR | SSIM | LPIPS | Size (MB) | FPS |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(row_line("Ours", ours_d))
        for bname in BASELINE_NAMES:
            key, block = pick(db_avg, bname)
            if block is None:
                continue
            lines.append(row_line(key, block))
        lines.append("")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", default=DEFAULT_TEX)
    parser.add_argument("--csv", default=os.path.join(ROOT, "results", "four_scene_official_compare.csv"))
    parser.add_argument("--md", default=os.path.join(ROOT, "results", "four_scene_official_compare.md"))
    parser.add_argument("--train", default=DEFAULT_MODELS["train"])
    parser.add_argument("--truck", default=DEFAULT_MODELS["truck"])
    parser.add_argument("--drjohnson", default=DEFAULT_MODELS["drjohnson"])
    parser.add_argument("--playroom", default=DEFAULT_MODELS["playroom"])
    args = parser.parse_args()

    ours = {}
    for scene, path in (
        ("train", args.train),
        ("truck", args.truck),
        ("drjohnson", args.drjohnson),
        ("playroom", args.playroom),
    ):
        rec = load_ours(path)
        if rec is None:
            print("missing results.json:", scene, path)
            continue
        ours[scene] = rec
        print(scene, rec)

    if not ours:
        raise SystemExit("no official metrics yet")

    tandt_tex, _ = load_tex_baselines(args.tex)
    db_tex = load_db_tex(args.tex)
    tandt_avg, db_avg = load_avg_both(args.tex)
    write_csv(args.csv, ours, tandt_tex, db_tex, tandt_avg, db_avg)
    write_md(args.md, ours, tandt_tex, db_tex, tandt_avg, db_avg)
    print("Wrote", args.csv)
    print("Wrote", args.md)


if __name__ == "__main__":
    main()
