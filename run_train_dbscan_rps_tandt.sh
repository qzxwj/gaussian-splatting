#!/bin/bash
# Train DBSCAN+Polynomial grouping with reconstruction-aware pruning on T&T train.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
GPU_ID="${GPU_ID:-5}"
DATA_DIR="${DATA_DIR:-/home/lsh/Data/xwj/data/tandt/train}"
MODEL_BASE_DIR="${MODEL_BASE_DIR:-${ROOT}/outputs/tandt_train_dbscan_rps}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_DIR="${MODEL_BASE_DIR}_${TIMESTAMP}"

if [ ! -d "${DATA_DIR}/sparse" ]; then
    echo "Error: COLMAP sparse directory not found under ${DATA_DIR}" >&2
    exit 1
fi

conda run -n change_splatting python -c \
    "import yaml, sklearn, scipy; import diff_gaussian_rasterization; import simple_knn._C"

mkdir -p "${MODEL_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${PYTHONPATH:-}:${ROOT}"

{
    echo "started_at=${TIMESTAMP}"
    echo "data_dir=${DATA_DIR}"
    echo "gpu_id=${GPU_ID}"
    echo "group_schedule=rps_event"
    echo "git_head=$(git -C "${ROOT}" rev-parse HEAD)"
    git -C "${ROOT}" status --short
} > "${MODEL_DIR}/experiment_manifest.txt"

echo "Output directory: ${MODEL_DIR}"
cd "${ROOT}"

conda run --no-capture-output -n change_splatting python -u train.py \
    -s "${DATA_DIR}" \
    -m "${MODEL_DIR}" \
    --images images \
    --eval \
    --iterations 30000 \
    --save_iterations 7000 15000 30000 \
    --test_iterations 7000 15000 30000 \
    --checkpoint_iterations 3000 7000 10000 15000 20000 25000 \
    --iqr_multiplier 1.5 \
    --group_schedule rps_event \
    --rps_enabled \
    --rps_target_ratio 0.1 \
    --rps_beta 0.95 \
    --rps_check_interval 1000 \
    --rps_max_refine_steps 2000 \
    --rps_final_refine_steps 1000 \
    --rps_monitor_views 0 \
    --sps_gradient_views 8 \
    --sps_lambda_spatial 0.5 \
    --sps_lambda_frequency 0.5 \
    --sps_gamma_frequency 2.0 \
    --optimizer_type default \
    --disable_viewer \
    --quiet 2>&1 | tee "${MODEL_DIR}/console.log"
