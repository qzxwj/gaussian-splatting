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

EXTRA_ARGS=()
if [[ -n "${START_CHECKPOINT:-}" ]]; then
    if [[ ! -f "${START_CHECKPOINT}" ]]; then
        echo "START_CHECKPOINT not found: ${START_CHECKPOINT}" >&2
        exit 1
    fi
    EXTRA_ARGS+=(--start_checkpoint "${START_CHECKPOINT}")
    echo "START_CHECKPOINT=${START_CHECKPOINT}"
fi
if [[ "${FOUR_STATE:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--four_state_structure)
fi
if [[ "${RR_QAT:-0}" == "1" ]]; then
    EXTRA_ARGS+=(
        --rr_qat
        --rr_codec "${RR_CODEC:-rrgs3}"
        --rr_preset "${RR_PRESET:-quality}"
        --rr_qat_from_iter "${RR_QAT_FROM_ITER:-15001}"
        --rr_rate_from_iter "${RR_RATE_FROM_ITER:-20001}"
        --rr_rate_warmup "${RR_RATE_WARMUP:-2000}"
        --rr_lambda_rate "${RR_LAMBDA_RATE:-1e-5}"
        --rr_qat_warmup "${RR_QAT_WARMUP:-1000}"
        --rr_mask_from_iter "${RR_MASK_FROM_ITER:-22001}"
        --rr_v3_rate_weight "${RR_V3_RATE_WEIGHT:-1.0}"
        --rr_qat_max_initial_psnr_drop "${RR_QAT_MAX_INITIAL_PSNR_DROP:-1.0}"
        --rr_entropy_assignment_from_iter "${RR_ENTROPY_ASSIGNMENT_FROM_ITER:-20001}"
        --rr_group_mask_lambda "${RR_GROUP_MASK_LAMBDA:-1e-4}"
        --rr_reselect_start_iter "${RR_RESELECT_START_ITER:-18000}"
        --rr_reselect_end_iter "${RR_RESELECT_END_ITER:-27000}"
        --rr_reselect_interval "${RR_RESELECT_INTERVAL:-3000}"
    )
fi

cd "${ROOT}"
conda run --no-capture-output -n change_splatting python -u train.py \
    -s "${DATA_DIR}" \
    -m "${RUN_DIR}" \
    --images images \
    --eval \
    --iterations 30000 \
    --save_iterations 7000 15000 30000 \
    --test_iterations 7000 15000 30000 \
    --checkpoint_iterations 3000 6000 9000 12000 15000 20000 22000 30000 \
    --optimizer_type default \
    --three_axis_densify \
    "${EXTRA_ARGS[@]}" \
    --disable_viewer \
    --quiet 2>&1 | tee "${RUN_DIR}/console.log"
