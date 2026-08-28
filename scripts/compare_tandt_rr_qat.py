#!/usr/bin/env python3
"""Compare decoded T&T RR-QAT codec_eval.json against results.tex tab:tandt_full.

Does not invent numbers. If train/truck codec_eval.json are missing, skip CSV
conclusion generation and exit 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_TEX = "/home/lsh/Data/xwj/results/results.tex"
DEFAULT_LAUNCH = os.path.join(ROOT, "outputs", "tandt_rr_qat_launch.json")
DEFAULT_CSV = os.path.join(ROOT, "results", "tandt_rr_qat_compare.csv")
DEFAULT_CONCLUSION = os.path.join(ROOT, "results", "tandt_rr_qat_compare.md")

CELLCOLOR_RE = re.compile(r"\\cellcolor\{[^}]+\}\{([^}]+)\}")
CITEP_RE = re.compile(r"~?\\citep\{[^}]+\}")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")
VENUE_RE = re.compile(r"\s*\([^)]*'\d+\)\s*$")
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def _clean_method_name(raw: str) -> str:
    text = CELLCOLOR_RE.sub(r"\1", raw)
    text = CITEP_RE.sub("", text)
    text = text.replace("~", " ")
    text = LATEX_CMD_RE.sub("", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\n\r\\")
    text = VENUE_RE.sub("", text).strip()
    return text


def extract_labeled_table(tex: str, label: str) -> str:
    marker = r"\label{" + label + "}"
    idx = tex.find(marker)
    if idx < 0:
        raise ValueError("label not found: {}".format(label))
    begin = tex.rfind(r"\begin{table", 0, idx)
    if begin < 0:
        raise ValueError("no table environment for {}".format(label))
    end = tex.find(r"\end{table", idx)
    if end < 0:
        raise ValueError("unclosed table for {}".format(label))
    return tex[begin:end]


def parse_table_rows(table_tex: str, n_values: int = 10):
    tabular_start = table_tex.find(r"\begin{tabular}")
    tabular_end = table_tex.find(r"\end{tabular}")
    if tabular_start < 0 or tabular_end < 0:
        raise ValueError("no tabular environment")
    body = table_tex[tabular_start:tabular_end]
    rows = []
    buf = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(r"\begin{tabular}") or stripped.startswith(r"\end{tabular}"):
            continue
        if stripped in (r"\toprule", r"\midrule", r"\bottomrule") or stripped.startswith(r"\cmidrule"):
            continue
        if r"\multicolumn" in stripped or r"\multirow" in stripped:
            continue
        if r"\textit{" in stripped:
            continue
        buf.append(stripped)
        joined = " ".join(buf)
        if r"\\" not in joined:
            continue
        row_text = joined.split(r"\\", 1)[0]
        buf = []
        if "&" not in row_text:
            continue
        parts = row_text.split("&")
        name = _clean_method_name(parts[0])
        if not name or name.lower() in {"method", "d0", "d1", "d2"}:
            continue
        nums = []
        for part in parts[1:]:
            part = CELLCOLOR_RE.sub(r"\1", part)
            match = NUMBER_RE.search(part)
            if match:
                nums.append(float(match.group()))
        if len(nums) < n_values:
            continue
        rows.append((name, nums[:n_values]))
    return rows


def metrics_from_five(values):
    return {
        "PSNR": values[0],
        "SSIM": values[1],
        "LPIPS": values[2],
        "Size_MB": values[3],
        "FPS": values[4],
    }


def load_tex_baselines(tex_path: str):
    with open(tex_path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    full_rows = parse_table_rows(extract_labeled_table(tex, "tab:tandt_full"), 10)
    avg_rows = parse_table_rows(extract_labeled_table(tex, "tab:comparison_tandt_db"), 10)
    per_scene = {}
    for name, nums in full_rows:
        per_scene[name] = {
            "train": metrics_from_five(nums[0:5]),
            "truck": metrics_from_five(nums[5:10]),
        }
    averages = {}
    for name, nums in avg_rows:
        averages[name] = metrics_from_five(nums[0:5])
    return per_scene, averages


def load_codec_eval(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    required = ("PSNR", "SSIM", "LPIPS")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError("{} missing keys: {}".format(path, missing))
    size = data.get("bitstream_mb")
    if size is None and "bitstream_bytes" in data:
        size = data["bitstream_bytes"] / (1024.0 * 1024.0)
    return {
        "PSNR": float(data["PSNR"]),
        "SSIM": float(data["SSIM"]),
        "LPIPS": float(data["LPIPS"]),
        "Size_MB": float(size),
        "FPS": float(data["FPS"]) if "FPS" in data else None,
        "path": path,
        "n_gaussians": data.get("n_gaussians"),
        "bitstream_bytes": data.get("bitstream_bytes"),
        "preset": data.get("preset"),
    }


def mean_metrics(a, b):
    out = {}
    for key in ("PSNR", "SSIM", "LPIPS", "Size_MB", "FPS"):
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            out[key] = None
        else:
            out[key] = 0.5 * (float(va) + float(vb))
    return out


def fmt(value, digits=4):
    if value is None:
        return ""
    return "{:.{digits}f}".format(float(value), digits=digits)


def delta(ours, baseline, key):
    if ours.get(key) is None or baseline.get(key) is None:
        return None
    return float(ours[key]) - float(baseline[key])


def find_codec_eval(launch, scene):
    if launch:
        entry = launch.get(scene) or {}
        run_dir = entry.get("run_dir")
        if run_dir:
            candidate = os.path.join(run_dir, "codec_eval.json")
            if os.path.isfile(candidate):
                return candidate
    pattern_root = os.path.join(ROOT, "outputs")
    prefix = "tandt_{}_three_axis_gpu".format(scene)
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


def write_csv(path, ours_train, ours_truck, ours_avg, per_scene, averages):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = [
        "scope", "method", "PSNR", "SSIM", "LPIPS", "Size_MB", "FPS",
        "ours_PSNR", "ours_SSIM", "ours_LPIPS", "ours_Size_MB", "ours_FPS",
        "d_PSNR", "d_SSIM", "d_LPIPS", "d_Size_MB", "d_FPS",
    ]
    scopes = [
        ("train", ours_train, {name: vals["train"] for name, vals in per_scene.items()}),
        ("truck", ours_truck, {name: vals["truck"] for name, vals in per_scene.items()}),
        ("tandt_avg", ours_avg, averages),
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scope, ours, table in scopes:
            writer.writerow({
                "scope": scope,
                "method": "Ours (FOUR_STATE+RR_QAT quality)",
                "PSNR": fmt(ours["PSNR"]),
                "SSIM": fmt(ours["SSIM"], 6),
                "LPIPS": fmt(ours["LPIPS"], 6),
                "Size_MB": fmt(ours["Size_MB"]),
                "FPS": fmt(ours.get("FPS"), 2),
                "ours_PSNR": fmt(ours["PSNR"]),
                "ours_SSIM": fmt(ours["SSIM"], 6),
                "ours_LPIPS": fmt(ours["LPIPS"], 6),
                "ours_Size_MB": fmt(ours["Size_MB"]),
                "ours_FPS": fmt(ours.get("FPS"), 2),
                "d_PSNR": "0",
                "d_SSIM": "0",
                "d_LPIPS": "0",
                "d_Size_MB": "0",
                "d_FPS": "0",
            })
            for method, baseline in table.items():
                writer.writerow({
                    "scope": scope,
                    "method": method,
                    "PSNR": fmt(baseline["PSNR"]),
                    "SSIM": fmt(baseline["SSIM"], 6),
                    "LPIPS": fmt(baseline["LPIPS"], 6),
                    "Size_MB": fmt(baseline["Size_MB"]),
                    "FPS": fmt(baseline["FPS"], 2),
                    "ours_PSNR": fmt(ours["PSNR"]),
                    "ours_SSIM": fmt(ours["SSIM"], 6),
                    "ours_LPIPS": fmt(ours["LPIPS"], 6),
                    "ours_Size_MB": fmt(ours["Size_MB"]),
                    "ours_FPS": fmt(ours.get("FPS"), 2),
                    "d_PSNR": fmt(delta(ours, baseline, "PSNR")),
                    "d_SSIM": fmt(delta(ours, baseline, "SSIM"), 6),
                    "d_LPIPS": fmt(delta(ours, baseline, "LPIPS"), 6),
                    "d_Size_MB": fmt(delta(ours, baseline, "Size_MB")),
                    "d_FPS": fmt(delta(ours, baseline, "FPS"), 2),
                })


def _pick(table, *names):
    for name in names:
        if name in table:
            return name, table[name]
    return None, None


def write_conclusion(path, ours_train, ours_truck, ours_avg, per_scene, averages):
    gs_name, gs = _pick(per_scene, "3DGS")
    hac_name, hac = _pick(per_scene, "HAC (highrate)")
    comp_name, comp = _pick(per_scene, "CompGS (highrate)")
    gs_avg_name, gs_avg = _pick(averages, "3DGS")
    hac_avg_name, hac_avg = _pick(averages, "HAC (highrate)")
    comp_avg_name, comp_avg = _pick(averages, "CompGS (highrate)")

    def size_drop(ours, baseline):
        if not ours or not baseline or not baseline.get("Size_MB"):
            return None
        return 100.0 * (1.0 - float(ours["Size_MB"]) / float(baseline["Size_MB"]))

    lines = []
    lines.append("# T&T FOUR_STATE+RR_QAT 对照 tab:tandt_full")
    lines.append("")
    lines.append("数字来自解码后的 codec_eval.json，不是训练日志里的单视角代理 PSNR。解码器仍是显式 3DGS，对比归入 Vanilla-GS-based，不与 Scaffold-GS 方法混成同一表示。")
    lines.append("")
    lines.append("Train：PSNR {}，SSIM {}，LPIPS {}，体积 {} MB，FPS {}。".format(
        fmt(ours_train["PSNR"]), fmt(ours_train["SSIM"], 4), fmt(ours_train["LPIPS"], 4),
        fmt(ours_train["Size_MB"]), fmt(ours_train.get("FPS"), 1),
    ))
    lines.append("Truck：PSNR {}，SSIM {}，LPIPS {}，体积 {} MB，FPS {}。".format(
        fmt(ours_truck["PSNR"]), fmt(ours_truck["SSIM"], 4), fmt(ours_truck["LPIPS"], 4),
        fmt(ours_truck["Size_MB"]), fmt(ours_truck.get("FPS"), 1),
    ))
    lines.append("两场景平均：PSNR {}，SSIM {}，LPIPS {}，体积 {} MB，FPS {}。".format(
        fmt(ours_avg["PSNR"]), fmt(ours_avg["SSIM"], 4), fmt(ours_avg["LPIPS"], 4),
        fmt(ours_avg["Size_MB"]), fmt(ours_avg.get("FPS"), 1),
    ))
    lines.append("")
    if gs is not None:
        drop_train = size_drop(ours_train, gs["train"])
        drop_truck = size_drop(ours_truck, gs["truck"])
        drop_avg = size_drop(ours_avg, gs_avg) if gs_avg else None
        lines.append(
            "相对 3DGS，Train 体积从 {} MB 降到 {} MB，下降约 {:.1f}%；Truck 从 {} MB 降到 {} MB，下降约 {:.1f}%；两场景平均下降约 {:.1f}%。质量上 Train PSNR 差 {:+.2f} dB，Truck 差 {:+.2f} dB。".format(
                fmt(gs["train"]["Size_MB"]), fmt(ours_train["Size_MB"]), drop_train or 0.0,
                fmt(gs["truck"]["Size_MB"]), fmt(ours_truck["Size_MB"]), drop_truck or 0.0,
                drop_avg or 0.0,
                delta(ours_train, gs["train"], "PSNR") or 0.0,
                delta(ours_truck, gs["truck"], "PSNR") or 0.0,
            )
        )
    if hac is not None and comp is not None:
        lines.append(
            "同档质量–体积位置：相对 CompGS highrate，Train 体积差 {:+.2f} MB、PSNR 差 {:+.2f} dB；相对 HAC highrate，Train 体积差 {:+.2f} MB、PSNR 差 {:+.2f} dB。HAC 属于 Scaffold-GS 一组，这里只作同数据集参照，不并入同一表示。".format(
                delta(ours_train, comp["train"], "Size_MB") or 0.0,
                delta(ours_train, comp["train"], "PSNR") or 0.0,
                delta(ours_train, hac["train"], "Size_MB") or 0.0,
                delta(ours_train, hac["train"], "PSNR") or 0.0,
            )
        )
    if hac_avg is not None and comp_avg is not None:
        lines.append(
            "T&T 平均列对照 CompGS highrate：PSNR 差 {:+.2f} dB、体积差 {:+.2f} MB；对照 HAC highrate：PSNR 差 {:+.2f} dB、体积差 {:+.2f} MB。".format(
                delta(ours_avg, comp_avg, "PSNR") or 0.0,
                delta(ours_avg, comp_avg, "Size_MB") or 0.0,
                delta(ours_avg, hac_avg, "PSNR") or 0.0,
                delta(ours_avg, hac_avg, "Size_MB") or 0.0,
            )
        )

    weaknesses = []
    if gs is not None:
        if (delta(ours_train, gs["train"], "PSNR") or 0) < -0.3:
            weaknesses.append("相对未压缩 3DGS 的 PSNR 仍有缺口")
        if ours_train.get("FPS") is not None and gs["train"].get("FPS") is not None:
            if float(ours_train["FPS"]) < 0.7 * float(gs["train"]["FPS"]):
                weaknesses.append("FPS 低于原版 3DGS")
        if hac is not None and (delta(ours_train, hac["train"], "Size_MB") or 0) > 5:
            weaknesses.append("体积尚未进入 HAC highrate 的量级")
    if weaknesses:
        lines.append("短板：" + "、".join(weaknesses) + "。")
    else:
        lines.append("短板需结合上表逐项看：体积、质量和 FPS 相对 Vanilla-GS 压缩方法的位次，而不是单独看某一列。")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Compare T&T RR-QAT codec_eval vs results.tex")
    parser.add_argument("--tex", default=DEFAULT_TEX)
    parser.add_argument("--launch", default=DEFAULT_LAUNCH)
    parser.add_argument("--train-eval")
    parser.add_argument("--truck-eval")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--conclusion", default=DEFAULT_CONCLUSION)
    args = parser.parse_args()

    launch = None
    if args.launch and os.path.isfile(args.launch):
        with open(args.launch, "r", encoding="utf-8") as handle:
            launch = json.load(handle)

    train_eval = args.train_eval or find_codec_eval(launch, "train")
    truck_eval = args.truck_eval or find_codec_eval(launch, "truck")
    missing = []
    if not train_eval or not os.path.isfile(train_eval):
        missing.append("train codec_eval.json")
    if not truck_eval or not os.path.isfile(truck_eval):
        missing.append("truck codec_eval.json")
    if missing:
        print("Waiting on training; skip CSV and conclusion. Missing: {}".format(", ".join(missing)))
        if launch:
            print("launch file: {}".format(args.launch))
            for scene in ("train", "truck"):
                entry = launch.get(scene) or {}
                print("  {} run_dir={} gpu={} pid={}".format(
                    scene, entry.get("run_dir"), entry.get("gpu"), entry.get("pid"),
                ))
        return 0

    per_scene, averages = load_tex_baselines(args.tex)
    if "3DGS" not in per_scene:
        print("Parsed methods from tab:tandt_full:", ", ".join(per_scene.keys()), file=sys.stderr)
        raise SystemExit("failed to parse 3DGS row from tab:tandt_full")

    ours_train = load_codec_eval(train_eval)
    ours_truck = load_codec_eval(truck_eval)
    ours_avg = mean_metrics(ours_train, ours_truck)
    write_csv(args.csv, ours_train, ours_truck, ours_avg, per_scene, averages)
    write_conclusion(args.conclusion, ours_train, ours_truck, ours_avg, per_scene, averages)
    print("Wrote {}".format(args.csv))
    print("Wrote {}".format(args.conclusion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
