#!/usr/bin/env python3
"""Fail-closed paper-target acceptance check for T&T ``train`` RRGS3."""

import argparse
import csv
import json
import math
import os


BASELINE = {
    "PSNR": 22.0143508911,
    "SSIM": 0.8213672042,
    "LPIPS": 0.1963578463,
}


def validate(run_dir):
    with open(os.path.join(run_dir, "codec_eval.json"), "r", encoding="utf-8") as handle:
        codec = json.load(handle)
    with open(os.path.join(run_dir, "train_log.csv"), "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    bitstream = os.path.join(run_dir, "bitstreams", "model.rrgs")
    actual_bytes = os.path.getsize(bitstream)
    thresholds = {
        "max_gaussians": 650_000,
        "max_bytes": 10_000_000,
        "min_psnr": BASELINE["PSNR"] - 0.5,
        "min_ssim": BASELINE["SSIM"] - 0.03,
        "max_lpips": BASELINE["LPIPS"] + 0.04,
        "max_proxy_decoded_psnr_delta": 0.05,
    }
    checks = {
        "completed_30000": bool(rows) and int(rows[-1]["iteration"]) == 30000,
        "final_stage_entropy_constrained": bool(rows) and rows[-1]["rr_stage"] == "ecvq_entropy_constrained",
        "self_contained_rrgs3": codec.get("format") == "rrgs3" and bool(codec.get("qat_state_used")),
        "bitstream_size_matches": int(codec["bitstream_bytes"]) == actual_bytes,
        "gaussian_budget": int(codec["n_gaussians"]) <= thresholds["max_gaussians"],
        "byte_budget": actual_bytes <= thresholds["max_bytes"],
        "psnr": float(codec["PSNR"]) >= thresholds["min_psnr"],
        "ssim": float(codec["SSIM"]) >= thresholds["min_ssim"],
        "lpips": float(codec["LPIPS"]) <= thresholds["max_lpips"],
        "proxy_decoder_parity": float(codec.get("proxy_decoded_psnr_delta", math.inf)) <= thresholds["max_proxy_decoded_psnr_delta"],
        "no_nonfinite_diagnostics": not any(
            name.startswith("nonfinite_iteration_") for name in os.listdir(run_dir)
        ),
    }
    result = {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": thresholds,
        "baseline": BASELINE,
        "actual": {
            "n_gaussians": int(codec["n_gaussians"]),
            "bitstream_bytes": actual_bytes,
            "PSNR": float(codec["PSNR"]),
            "SSIM": float(codec["SSIM"]),
            "LPIPS": float(codec["LPIPS"]),
            "proxy_decoded_psnr_delta": codec.get("proxy_decoded_psnr_delta"),
        },
    }
    output = os.path.join(run_dir, "acceptance_rrgs3.json")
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
