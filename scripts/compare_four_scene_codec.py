#!/usr/bin/env python3
"""Compare four-scene RRGS3 QAT codec_eval.json against results.tex.

Baselines: 3DGS, RDO-Gaussian (highrate), LocoGS from tab:tandt_full,
tab:db_full, and tab:comparison_tandt_db.

Size is bitstream_mb from codec_eval.json, not 59-float PLY size.
Uncompressed reconstruction test numbers are reported only as a QAT
quality delta, never mixed into the compressed Size column.

Does not invent numbers. Exits 0 without writing tables if any scene
is missing codec_eval.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_four_scene_official import load_avg_both, load_db_tex, load_ours, pick
from compare_tandt_rr_qat import load_codec_eval, load_tex_baselines, mean_metrics

DEFAULT_TEX = "/home/lsh/Data/xwj/results/results.tex"
DEFAULT_LAUNCH = os.path.join(ROOT, "outputs", "four_scene_rr_qat_launch.json")
DEFAULT_CSV = os.path.join(ROOT, "results", "four_scene_codec_compare.csv")
DEFAULT_MD = os.path.join(ROOT, "results", "four_scene_codec_compare.md")
BASELINE_NAMES = ("3DGS", "RDO-Gaussian (highrate)", "LocoGS")
SCENES = ("train", "truck", "drjohnson", "playroom")
UNCOMPRESSED_DIRS = {
    "train": os.path.join(ROOT, "outputs", "tandt_train_three_axis_gpu7_20260828_001107"),
    "truck": os.path.join(ROOT, "outputs", "tandt_truck_three_axis_gpu0_20260827_234443"),
    "drjohnson": os.path.join(ROOT, "outputs", "blending_drjohnson_three_axis_gpu0_20260827_225659"),
    "playroom": os.path.join(ROOT, "outputs", "blending_playroom_three_axis_gpu0_20260827_232156"),
}
OUTPUT_PREFIX = {
    "train": "tandt_train_three_axis_gpu",
    "truck": "tandt_truck_three_axis_gpu",
    "drjohnson": "blending_drjohnson_three_axis_gpu",
    "playroom": "blending_playroom_three_axis_gpu",
}


def fmt(value, digits=2):
    if value is None:
        return ""
    return "{:.{n}f}".format(float(value), n=digits)


def delta(ours, baseline, key):
    if ours is None or baseline is None:
        return None
    if ours.get(key) is None or baseline.get(key) is None:
        return None
    return float(ours[key]) - float(baseline[key])


def mean_pair(a, b):
    return mean_metrics(a, b)


def find_codec_eval(launch, scene):
    if launch:
        entry = launch.get(scene) or {}
        run_dir = entry.get("run_dir")
        if run_dir:
            candidate = os.path.join(run_dir, "codec_eval.json")
            if os.path.isfile(candidate):
                return candidate
    pattern_root = os.path.join(ROOT, "outputs")
    prefix = OUTPUT_PREFIX[scene]
    matches = []
    if os.path.isdir(pattern_root):
        for name in os.listdir(pattern_root):
            if not name.startswith(prefix):
                continue
            candidate = os.path.join(pattern_root, name, "codec_eval.json")
            if os.path.isfile(candidate):
                matches.append(candidate)
    if not matches:
        return None
    matches.sort(key=os.path.getmtime, reverse=True)
    return matches[0]


def write_csv(path, ours, uncompressed, tandt_tex, db_tex, tandt_avg, db_avg):
    fields = [
        "scope", "method", "PSNR", "SSIM", "LPIPS", "Size_MB", "FPS",
        "ours_PSNR", "ours_SSIM", "ours_LPIPS", "ours_Size_MB", "ours_FPS",
        "d_PSNR", "d_SSIM", "d_LPIPS", "d_Size_MB", "d_FPS",
        "uncompressed_PSNR", "qat_d_PSNR",
    ]
    rows = []

    def add(scope, method, baseline, ours_m, uncomp=None):
        src = baseline if baseline else ours_m
        row = {
            "scope": scope,
            "method": method,
            "PSNR": fmt(src.get("PSNR"), 2),
            "SSIM": fmt(src.get("SSIM"), 3),
            "LPIPS": fmt(src.get("LPIPS"), 3),
            "Size_MB": fmt(src.get("Size_MB"), 2),
            "FPS": fmt(src.get("FPS"), 1),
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
            "uncompressed_PSNR": fmt(uncomp.get("PSNR"), 2) if uncomp else "",
            "qat_d_PSNR": fmt(delta(ours_m, uncomp, "PSNR"), 2) if uncomp else "",
        }
        if method.startswith("Ours"):
            row["PSNR"] = row["ours_PSNR"]
            row["SSIM"] = row["ours_SSIM"]
            row["LPIPS"] = row["ours_LPIPS"]
            row["Size_MB"] = row["ours_Size_MB"]
            row["FPS"] = row["ours_FPS"]
        rows.append(row)

    for scene in SCENES:
        add(scene, "Ours (RRGS3 QAT quality)", None, ours[scene], uncompressed.get(scene))
        src = tandt_tex if scene in ("train", "truck") else db_tex
        for bname in BASELINE_NAMES:
            key, block = pick(src, bname)
            if block is None:
                continue
            add(scene, key, block[scene], ours[scene], uncompressed.get(scene))

    if "train" in ours and "truck" in ours:
        ours_t = mean_pair(ours["train"], ours["truck"])
        un_t = None
        if uncompressed.get("train") and uncompressed.get("truck"):
            un_t = mean_pair(uncompressed["train"], uncompressed["truck"])
        add("T&T mean", "Ours (RRGS3 QAT quality)", None, ours_t, un_t)
        for bname in BASELINE_NAMES:
            key, block = pick(tandt_avg, bname)
            if block is None:
                continue
            add("T&T mean", key, block, ours_t, un_t)
    if "drjohnson" in ours and "playroom" in ours:
        ours_d = mean_pair(ours["drjohnson"], ours["playroom"])
        un_d = None
        if uncompressed.get("drjohnson") and uncompressed.get("playroom"):
            un_d = mean_pair(uncompressed["drjohnson"], uncompressed["playroom"])
        add("DB mean", "Ours (RRGS3 QAT quality)", None, ours_d, un_d)
        for bname in BASELINE_NAMES:
            key, block = pick(db_avg, bname)
            if block is None:
                continue
            add("DB mean", key, block, ours_d, un_d)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_md(path, ours, uncompressed, tandt_tex, db_tex, tandt_avg, db_avg):
    lines = []
    lines.append("# 四场景 RRGS3 QAT 码流评测 vs 3DGS / RDO-Gaussian / LocoGS")
    lines.append("")
    lines.append(
        "数字来自训练结束写入的 codec_eval.json：解码后的 test PSNR / SSIM / LPIPS / FPS，"
        "体积为 bitstream_mb，不是 59-float 未压缩 PLY 公式。RDO-Gaussian 取 highrate。"
        "上一轮未压缩官方 test 数字只作为 QAT 质量差参照，不与压缩方法的 Size 列混报。"
        "首轮默认 1.0 dB 硬代理门控：train 掉 1.24 dB、drjohnson 1.09 dB、playroom 3.35 dB，未过关；"
        "truck 掉 0.90 dB 过关。随后三场景用 RR_QAT_MAX_INITIAL_PSNR_DROP=4.0 重跑，未改 train.py。"
    )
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
        lines.append("## {}".format(title))
        lines.append("")
        rec = ours[scene]
        extra = []
        if rec.get("n_gaussians") is not None:
            extra.append("N={}".format(int(rec["n_gaussians"])))
        if rec.get("preset"):
            extra.append("preset={}".format(rec["preset"]))
        extra.append("eval={}".format(rec.get("path", "")))
        lines.append("Ours：" + "，".join(extra) + "。")
        lines.append("")
        un = uncompressed.get(scene)
        if un is not None:
            dpsnr = delta(rec, un, "PSNR")
            lines.append(
                "相对本场景未压缩重建 test：PSNR {:+.2f} dB（未压缩 {} → QAT {}）。未压缩体积按 59-float 为 {} MB，QAT Size 改用码流 {} MB。".format(
                    0.0 if dpsnr is None else dpsnr,
                    fmt(un.get("PSNR"), 2),
                    fmt(rec.get("PSNR"), 2),
                    fmt(un.get("Size_MB"), 2),
                    fmt(rec.get("Size_MB"), 2),
                )
            )
            lines.append("")
        lines.append("| Method | PSNR | SSIM | LPIPS | Size (MB) | FPS |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(row_line("Ours (RRGS3 QAT quality)", rec))
        for bname in BASELINE_NAMES:
            key, block = pick(tex_table, bname)
            if block is None:
                continue
            lines.append(row_line(key, block[scene]))
        gs_name, gs = pick(tex_table, "3DGS")
        rdo_name, rdo = pick(tex_table, "RDO-Gaussian (highrate)")
        loco_name, loco = pick(tex_table, "LocoGS")
        notes = []
        if gs is not None:
            notes.append(
                "相对 3DGS：PSNR {:+.2f} dB，体积 {:+.2f} MB。".format(
                    delta(rec, gs[scene], "PSNR") or 0.0,
                    delta(rec, gs[scene], "Size_MB") or 0.0,
                )
            )
        if rdo is not None:
            notes.append(
                "相对 RDO-Gaussian highrate：PSNR {:+.2f} dB，体积 {:+.2f} MB。".format(
                    delta(rec, rdo[scene], "PSNR") or 0.0,
                    delta(rec, rdo[scene], "Size_MB") or 0.0,
                )
            )
        if loco is not None:
            notes.append(
                "相对 LocoGS：PSNR {:+.2f} dB，体积 {:+.2f} MB。".format(
                    delta(rec, loco[scene], "PSNR") or 0.0,
                    delta(rec, loco[scene], "Size_MB") or 0.0,
                )
            )
        if notes:
            lines.append("")
            lines.extend(notes)
        lines.append("")

    scene_table("Tanks and Temples / train", "train", tandt_tex)
    scene_table("Tanks and Temples / truck", "truck", tandt_tex)
    scene_table("Deep Blending / drjohnson", "drjohnson", db_tex)
    scene_table("Deep Blending / playroom", "playroom", db_tex)

    def mean_section(title, scope_keys, avg_table):
        lines.append("## {}".format(title))
        lines.append("")
        ours_m = mean_pair(ours[scope_keys[0]], ours[scope_keys[1]])
        lines.append("| Method | PSNR | SSIM | LPIPS | Size (MB) | FPS |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(row_line("Ours (RRGS3 QAT quality)", ours_m))
        for bname in BASELINE_NAMES:
            key, block = pick(avg_table, bname)
            if block is None:
                continue
            lines.append(row_line(key, block))
        lines.append("")

    mean_section("T&T 两场景平均", ("train", "truck"), tandt_avg)
    mean_section("Deep Blending 两场景平均", ("drjohnson", "playroom"), db_avg)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Compare four-scene RRGS3 QAT codec_eval vs results.tex")
    parser.add_argument("--tex", default=DEFAULT_TEX)
    parser.add_argument("--launch", default=DEFAULT_LAUNCH)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--md", default=DEFAULT_MD)
    parser.add_argument("--train-eval")
    parser.add_argument("--truck-eval")
    parser.add_argument("--drjohnson-eval")
    parser.add_argument("--playroom-eval")
    args = parser.parse_args()

    launch = None
    if args.launch and os.path.isfile(args.launch):
        with open(args.launch, "r", encoding="utf-8") as handle:
            launch = json.load(handle)

    eval_args = {
        "train": args.train_eval,
        "truck": args.truck_eval,
        "drjohnson": args.drjohnson_eval,
        "playroom": args.playroom_eval,
    }
    missing = []
    eval_paths = {}
    for scene in SCENES:
        path = eval_args[scene] or find_codec_eval(launch, scene)
        if not path or not os.path.isfile(path):
            missing.append("{} codec_eval.json".format(scene))
        else:
            eval_paths[scene] = path
    if missing:
        print("Waiting on training; skip CSV and markdown. Missing: {}".format(", ".join(missing)))
        if launch:
            print("launch file: {}".format(args.launch))
            for scene in SCENES:
                entry = launch.get(scene) or {}
                print("  {} run_dir={} gpu={} pid={}".format(
                    scene, entry.get("run_dir"), entry.get("gpu"), entry.get("pid"),
                ))
        return 0

    tandt_tex, _ = load_tex_baselines(args.tex)
    db_tex = load_db_tex(args.tex)
    tandt_avg, db_avg = load_avg_both(args.tex)
    if "3DGS" not in tandt_tex:
        print("Parsed T&T methods:", ", ".join(tandt_tex.keys()), file=sys.stderr)
        raise SystemExit("failed to parse 3DGS row from tab:tandt_full")
    if "3DGS" not in db_tex:
        print("Parsed DB methods:", ", ".join(db_tex.keys()), file=sys.stderr)
        raise SystemExit("failed to parse 3DGS row from tab:db_full")

    ours = {}
    for scene, path in eval_paths.items():
        rec = load_codec_eval(path)
        ours[scene] = rec
        print(scene, rec)

    uncompressed = {}
    for scene, model_dir in UNCOMPRESSED_DIRS.items():
        rec = load_ours(model_dir)
        if rec is not None:
            uncompressed[scene] = rec

    write_csv(args.csv, ours, uncompressed, tandt_tex, db_tex, tandt_avg, db_avg)
    write_md(args.md, ours, uncompressed, tandt_tex, db_tex, tandt_avg, db_avg)
    print("Wrote {}".format(args.csv))
    print("Wrote {}".format(args.md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
