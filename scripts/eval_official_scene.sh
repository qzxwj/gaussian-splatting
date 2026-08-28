#!/usr/bin/env bash
# Official test eval for one trained scene: render test views then metrics.py.
# Required env: GPU_ID, MODEL_DIR
# Optional: SOURCE_DIR (defaults to cfg_args), ITERATION (default 30000)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -z "${GPU_ID:-}" || -z "${MODEL_DIR:-}" ]]; then
    echo "Required env: GPU_ID, MODEL_DIR" >&2
    exit 1
fi

ITERATION="${ITERATION:-30000}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"
cd "${ROOT}"

EXTRA=()
if [[ -n "${SOURCE_DIR:-}" ]]; then
    EXTRA+=(-s "${SOURCE_DIR}")
fi

echo "[$(date +%F\ %T)] render GPU=${GPU_ID} MODEL=${MODEL_DIR} ITER=${ITERATION}"
conda run --no-capture-output -n change_splatting python -u render.py \
    -m "${MODEL_DIR}" \
    --iteration "${ITERATION}" \
    --eval \
    --skip_train \
    --quiet \
    "${EXTRA[@]}"

echo "[$(date +%F\ %T)] metrics GPU=${GPU_ID} MODEL=${MODEL_DIR}"
conda run --no-capture-output -n change_splatting python -u metrics.py \
    -m "${MODEL_DIR}"

echo "[$(date +%F\ %T)] fps GPU=${GPU_ID} MODEL=${MODEL_DIR}"
conda run --no-capture-output -n change_splatting python -u scripts/measure_test_fps.py \
    -m "${MODEL_DIR}" \
    --iteration "${ITERATION}" \
    --eval \
    --quiet \
    "${EXTRA[@]}"

echo "[$(date +%F\ %T)] done GPU=${GPU_ID} MODEL=${MODEL_DIR}"
