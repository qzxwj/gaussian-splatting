#!/usr/bin/env bash
# Thin wrapper around run_three_axis_scene.sh for T&T train (GPU 6 defaults).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GPU_ID="${GPU_ID:-6}"
export DATA_DIR="${DATA_DIR:-/home/lsh/Data/xwj/data/tandt/train}"
exec bash "${ROOT}/scripts/run_three_axis_scene.sh"
