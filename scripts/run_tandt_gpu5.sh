#!/usr/bin/env bash
# GPU 5 queue: Tanks and Temples truck then train (serial).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GPU_ID=5

export DATA_DIR=/home/lsh/Data/xwj/data/tandt/truck
bash "${ROOT}/scripts/run_three_axis_scene.sh"

export DATA_DIR=/home/lsh/Data/xwj/data/tandt/train
bash "${ROOT}/scripts/run_three_axis_scene.sh"
