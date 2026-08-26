#!/bin/bash
# ============================================================================
# Train DBSCAN+Polynomial grouping on a Tanks&Temples scene.
# ============================================================================

set -e

echo "================================================================================"
echo "Starting DBSCAN Training on T&T train scene"
echo "================================================================================"

ROOT="$(cd "$(dirname "$0")" && pwd)"
GPU_ID="${GPU_ID:-7}"
DATA_DIR="${DATA_DIR:-/home/lsh/Data/xwj/data/tandt/train}"
MODEL_BASE_DIR="${MODEL_BASE_DIR:-${ROOT}/outputs/tandt_train_dbscan}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${PYTHONPATH:-}:${ROOT}"

echo "[INFO] Using CUDA device: $CUDA_VISIBLE_DEVICES"

# Create timestamped output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
MODEL_DIR="${MODEL_BASE_DIR}_${TIMESTAMP}"

mkdir -p "${MODEL_DIR}"

echo "[INFO] Data path: ${DATA_DIR}"
echo "[INFO] Output model directory: ${MODEL_DIR}"

# Check if data exists
if [ ! -d "${DATA_DIR}/sparse" ]; then
    echo "[ERROR] COLMAP sparse directory not found!"
    exit 1
fi

echo "[INFO] Found valid COLMAP data structure"

cd "${ROOT}"

# Run training
echo ""
echo "================================================================================"
echo "STARTING TRAINING WITH DBSCAN GROUPING"
echo "================================================================================"
echo ""
echo "Parameters:"
echo "  - Scene: T&T train"
echo "  - Model path: ${MODEL_DIR}"
echo "  - GPU: Device ${GPU_ID}"
echo "  - Iterations: 30,000"
echo "  - Grouping method: dbscan_polynomial"
echo "  - eps_s_mode=knn_median, eps_d=0.2, eps_c=0.15, min_samples=8"
echo "  - mse_threshold=0.03, s_min=100"
echo ""

conda run -n change_splatting python train.py \
    -s "${DATA_DIR}" \
    -m "${MODEL_DIR}" \
    --images images \
    --eval \
    --iterations 30000 \
    --save_iterations 7000 30000 \
    --test_iterations 7000 30000 \
    --iqr_multiplier 1.5 \
    --optimizer_type default \
    --quiet

echo ""
echo "================================================================================"
echo "TRAINING COMPLETE!"
echo "Model saved to: ${MODEL_DIR}"
echo "================================================================================"
