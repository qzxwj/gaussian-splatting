#!/usr/bin/env bash
# Train, compress, decode, and evaluate one scene end to end.
# Generic 0--30000 multi-cue densification and causal residual compression.
# Required env: GPU_ID, DATA_DIR
# Optional: RUN_DIR, START_CHECKPOINT and rate/QAT memory knobs.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/lsh/Documents/miniconda3/envs/change_splatting/bin/python}"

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
RUN_DIR="${RUN_DIR:-${ROOT}/outputs/${DATASET_NAME}_${SCENE_NAME}_causal_residual_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)}"

CHECKPOINT_ARGS=()
if [[ -n "${START_CHECKPOINT:-}" ]]; then
  if [[ ! -f "${START_CHECKPOINT}" ]]; then
    echo "START_CHECKPOINT not found: ${START_CHECKPOINT}" >&2
    exit 1
  fi
  CHECKPOINT_ARGS=(--start_checkpoint "${START_CHECKPOINT}")
fi

mkdir -p "${RUN_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}"
cd "${ROOT}"

echo "GPU_ID=${GPU_ID}"
echo "DATA_DIR=${DATA_DIR}"
echo "RUN_DIR=${RUN_DIR}"
echo "PIPELINE=multi-cue-budgeted-densification+causal-geometry-residuals+causal-SH-residuals"
echo "START_CHECKPOINT=${START_CHECKPOINT:-}"

"${PYTHON_BIN}" -u "${ROOT}/train.py" \
  -s "${DATA_DIR}" \
  -m "${RUN_DIR}" \
  --eval \
  --quiet \
  --disable_viewer \
  --iterations 30000 \
  --densify_until_iter 15000 \
  --densification_interval 1000 \
  --densification_policy_interval 1000 \
  --multi_cue_densify \
  --compression_qat \
  --compression_qat_from_iter 15001 \
  --compression_qat_warmup 3000 \
  --compression_rate_from_iter 23001 \
  --compression_rate_warmup 3000 \
  --compression_lambda_rate "${COMPRESSION_LAMBDA_RATE:-1e-6}" \
  --appearance_vq_codebook_size 256 \
  --compression_rate_sample_size "${COMPRESSION_RATE_SAMPLE_SIZE:-8192}" \
  --compression_rate_update_interval "${COMPRESSION_RATE_UPDATE_INTERVAL:-4}" \
  --appearance_context_lr "${APPEARANCE_CONTEXT_LR:-0.0002}" \
  --appearance_vq_loss_weight "${APPEARANCE_VQ_LOSS_WEIGHT:-0.05}" \
  --test_iterations 15000 18000 23000 26000 30000 \
  --save_iterations 30000 \
  --checkpoint_iterations 30000 \
  "${CHECKPOINT_ARGS[@]}" \
  2>&1 | tee "${RUN_DIR}/console.log"
