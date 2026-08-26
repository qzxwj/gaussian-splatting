#!/usr/bin/env bash
# GPU 4 queue: Deep Blending drjohnson then playroom (serial).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export GPU_ID=4

export DATA_DIR=/home/lsh/Data/xwj/data/blending/drjohnson
bash "${ROOT}/scripts/run_three_axis_scene.sh"

export DATA_DIR=/home/lsh/Data/xwj/data/blending/playroom
bash "${ROOT}/scripts/run_three_axis_scene.sh"
