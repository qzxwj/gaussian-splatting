#!/usr/bin/env bash
# Serial scene queue: wait for a free GPU, then run each DATA_DIR in order.
# Usage: run_serial_scenes.sh PREFERRED_GPU EXCLUDE_CSV DIR [DIR ...]
# EXCLUDE_CSV is comma-separated GPU indices, or empty.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 PREFERRED_GPU EXCLUDE_CSV DIR [DIR ...]" >&2
    exit 1
fi

PREFERRED_GPU="$1"
EXCLUDE_CSV="$2"
shift 2

for DATA_DIR in "$@"; do
    EXCLUDE_ARGS=()
    if [[ -n "${EXCLUDE_CSV}" ]]; then
        IFS=',' read -r -a EXCLUDE_ARGS <<< "${EXCLUDE_CSV}"
    fi
    if [[ ${#EXCLUDE_ARGS[@]} -gt 0 ]]; then
        GPU_ID="$(bash "${ROOT}/scripts/wait_and_pick_gpu.sh" "${PREFERRED_GPU}" -- "${EXCLUDE_ARGS[@]}")"
    else
        GPU_ID="$(bash "${ROOT}/scripts/wait_and_pick_gpu.sh" "${PREFERRED_GPU}")"
    fi
    export DATA_DIR GPU_ID
    echo "[$(date +%F\ %T)] GPU_ID=${GPU_ID} DATA_DIR=${DATA_DIR}"
    bash "${ROOT}/scripts/run_three_axis_scene.sh"
done
echo "[$(date +%F\ %T)] queue finished prefer_gpu=${PREFERRED_GPU}"
