#!/usr/bin/env bash
# Generic three-axis densify launcher. Required env: GPU_ID, DATA_DIR.
# Output: outputs/{dataset}_{scene}_three_axis_gpu{GPU_ID}_{timestamp}

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -z "${GPU_ID:-}" || -z "${DATA_DIR:-}" ]]; then
    echo "Required env: GPU_ID, DATA_DIR" >&2
    exit 1
fi

if [[ ! -d "${DATA_DIR}/sparse" || ! -d "${DATA_DIR}/images" ]]; then
    echo "Invalid scene directory: ${DATA_DIR}" >&2
    exit 1
fi

SCENE_NAME="$(basename "${DATA_DIR}")"
DATASET_NAME="$(basename "$(dirname "${DATA_DIR}")")"
RUN_DIR="${ROOT}/outputs/${DATASET_NAME}_${SCENE_NAME}_three_axis_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)"

mkdir -p "${RUN_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"

echo "GPU_ID=${GPU_ID}"
echo "DATA_DIR=${DATA_DIR}"
echo "RUN_DIR=${RUN_DIR}"

cd "${ROOT}"
conda run --no-capture-output -n change_splatting python -u train.py \
    -s "${DATA_DIR}" \
    -m "${RUN_DIR}" \
    --images images \
    --eval \
    --iterations 30000 \
    --save_iterations 7000 15000 30000 \
    --test_iterations 7000 15000 30000 \
    --checkpoint_iterations 3000 6000 9000 12000 15000 \
    --optimizer_type default \
    --three_axis_densify \
    --disable_viewer \
    --quiet 2>&1 | tee "${RUN_DIR}/console.log"
