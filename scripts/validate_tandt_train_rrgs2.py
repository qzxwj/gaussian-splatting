#!/usr/bin/env python3
"""Fail-closed acceptance check for the T&T train RRGS2 experiment."""

import argparse
import csv
import json
import math
import os


BASELINE = {
    "PSNR": 21.8927059173584,
    "SSIM": 0.8140079975128174,
    "LPIPS": 0.20763526856899261,
    "ply_bytes": 197_910_335,
}


def validate(run_dir):
    codec_path = os.path.join(run_dir, "codec_eval.json")
    bitstream_path = os.path.join(run_dir, "bitstreams", "model.rrgs")
    train_log_path = os.path.join(run_dir, "train_log.csv")
    with open(codec_path, "r", encoding="utf-8") as handle:
        codec = json.load(handle)
    with open(train_log_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    actual_bytes = os.path.getsize(bitstream_path)
    thresholds = {
        "max_bytes": 10_000_000,
        "min_psnr": BASELINE["PSNR"] - 0.5,
        "min_ssim": BASELINE["SSIM"] - 0.03,
        "max_lpips": BASELINE["LPIPS"] + 0.04,
        "max_proxy_decoded_psnr_delta": 0.05,
    }
    checks = {
        "completed_30000": bool(rows) and int(rows[-1]["iteration"]) == 30000,
        "final_stage_rate_full": bool(rows) and rows[-1]["rr_stage"] == "rate_full",
        "bitstream_size_matches": int(codec["bitstream_bytes"]) == actual_bytes,
        "bitstream_under_10MB": actual_bytes <= thresholds["max_bytes"],
        "psnr": float(codec["PSNR"]) >= thresholds["min_psnr"],
        "ssim": float(codec["SSIM"]) >= thresholds["min_ssim"],
        "lpips": float(codec["LPIPS"]) <= thresholds["max_lpips"],
        "proxy_codec_parity": float(
            codec.get("proxy_decoded_psnr_delta", math.inf)
        ) <= thresholds["max_proxy_decoded_psnr_delta"],
        "self_contained_rrgs2": codec.get("format") == "rrgs2"
        and bool(codec.get("qat_state_used")),
        "no_nonfinite_diagnostics": not any(
            name.startswith("nonfinite_iteration_")
            for name in os.listdir(run_dir)
        ),
    }
    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": thresholds,
        "baseline": BASELINE,
        "actual": {
            "bitstream_bytes": actual_bytes,
            "compression_ratio_vs_ply": BASELINE["ply_bytes"] / actual_bytes,
            "PSNR": float(codec["PSNR"]),
            "SSIM": float(codec["SSIM"]),
            "LPIPS": float(codec["LPIPS"]),
            "proxy_decoded_psnr_delta": codec.get(
                "proxy_decoded_psnr_delta"
            ),
        },
    }
    output = os.path.join(run_dir, "acceptance.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    return result, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    args = parser.parse_args()
    result, output = validate(os.path.abspath(args.run_dir))
    print(json.dumps(result, indent=2, sort_keys=True))
    print("wrote {}".format(output))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
