"""Actual-bitstream rate--distortion search for the RRGS codec."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

from utils.rr_codec import restore_side_information
from utils.rr_paper_codec import PaperCodecConfig, compress_ply_v2, decompress_to_ply_v2
from compress import load_paper_state, load_side_information, resolve_ply


PRESETS = ("quality", "balanced", "aggressive")


def read_psnr(model_path):
    with open(os.path.join(model_path, "results.json"), "r", encoding="utf-8") as handle:
        results = json.load(handle)
    methods = [value for key, value in results.items() if key.startswith("ours_")]
    if not methods:
        raise ValueError(f"no ours_* metric in {model_path}/results.json")
    return float(methods[-1]["PSNR"])


def evaluate(source_path, model_path, python):
    subprocess.run([
        python, "render.py", "-s", source_path, "-m", model_path,
        "--eval", "--iteration", "30000", "--skip_train", "--quiet",
    ], check=True)
    subprocess.run([python, "metrics.py", "-m", model_path], check=True)
    return read_psnr(model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RRGS actual-rate RD search")
    parser.add_argument("--model_path", "-m", required=True)
    parser.add_argument("--source_path", "-s", required=True)
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--max_psnr_drop", type=float, default=0.2)
    parser.add_argument("--baseline_psnr", type=float)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    baseline = args.baseline_psnr
    if baseline is None:
        baseline = read_psnr(args.model_path)
    source_ply = resolve_ply(args.model_path)
    side_information = load_side_information(args.model_path)
    paper_state = load_paper_state(args.model_path)
    records = []
    for name in PRESETS:
        candidate = os.path.join(args.output, name)
        stream = os.path.join(candidate, "model.rrgs")
        decoded_ply = os.path.join(candidate, "decoded", "point_cloud", "iteration_30000", "point_cloud.ply")
        compression = compress_ply_v2(
            source_ply, stream, PaperCodecConfig.for_preset(name),
            side_information=side_information,
            paper_state=paper_state if paper_state is not None and paper_state.get("preset") == name else None,
        )
        decompress_to_ply_v2(stream, decoded_ply)
        restore_side_information(
            compression, os.path.join(candidate, "decoded")
        )
        psnr = evaluate(args.source_path, os.path.join(candidate, "decoded"), args.python)
        record = {
            "preset": name,
            "format": "rrgs2",
            "psnr": psnr,
            "psnr_drop": baseline - psnr,
            "bytes": compression["bitstream_bytes"],
            "qualifies": baseline - psnr <= args.max_psnr_drop,
            "bitstream": stream,
        }
        records.append(record)
        print(json.dumps(record))
    qualifying = [record for record in records if record["qualifies"]]
    if not qualifying:
        raise RuntimeError("no quantization preset met the requested PSNR budget")
    best = min(qualifying, key=lambda record: record["bytes"])
    shutil.copy2(best["bitstream"], os.path.join(args.output, "best.rrgs"))
    summary = {"baseline_psnr": baseline, "max_psnr_drop": args.max_psnr_drop, "best": best, "candidates": records}
    with open(os.path.join(args.output, "rd_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
