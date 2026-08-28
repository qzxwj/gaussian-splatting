#!/usr/bin/env bash
# Full RRGS3 acceptance run for Tanks and Temples "train".

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-/mnt/dataset/lsh/xwj/data/tandt/train}"

export DATA_DIR
export GPU_ID="${GPU_ID:-0}"
export FOUR_STATE="${FOUR_STATE:-1}"
export RR_QAT=1
export RR_CODEC="${RR_CODEC:-rrgs3}"
export RR_PRESET="${RR_PRESET:-balanced}"
export RR_QAT_FROM_ITER="${RR_QAT_FROM_ITER:-15001}"
export RR_RATE_FROM_ITER="${RR_RATE_FROM_ITER:-20001}"
export RR_RATE_WARMUP="${RR_RATE_WARMUP:-2000}"
export RR_LAMBDA_RATE="${RR_LAMBDA_RATE:-1e-5}"

exec bash "${ROOT}/scripts/run_three_axis_scene.sh"
