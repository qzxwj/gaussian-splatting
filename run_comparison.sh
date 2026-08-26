#!/bin/bash
# ============================================================================
# Script: Compare baseline vs DBSCAN grouping - Generate visualization
# Usage: ./run_comparison.sh <baseline_model_dir> <dbscan_model_dir>
# Example: ./run_comparison.sh ./outputs/baseline_ficus ./outputs/dbscan_ficus
# ============================================================================

set -e

echo "================================================================================"
echo "Change-Splatting Baseline vs DBSCAN Grouping Comparison"
echo "================================================================================"
echo ""

# Check if arguments provided
if [ $# -ne 2 ]; then
    echo "Usage: $0 <baseline_dir> <dbscan_dir>"
    echo ""
    echo "Example:"
    echo "  $0 /home/lsh/Data/xwj/change-splatting/outputs/baseline_ficus \\
       /home/lsh/Data/xwj/change-splatting/outputs/dbscan_ficus"
    exit 1
fi

BASELINE_DIR=$1
DBSCAN_DIR=$2
ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "Baseline model directory: ${BASELINE_DIR}"
echo "DBSCAN model directory: ${DBSCAN_DIR}"
echo ""

# Check if CSV files exist
if [ ! -f "${BASELINE_DIR}/train_log.csv" ]; then
    echo "Error: train_log.csv not found in ${BASELINE_DIR}"
    exit 1
fi

if [ ! -f "${DBSCAN_DIR}/train_log.csv" ]; then
    echo "Error: train_log.csv not found in ${DBSCAN_DIR}"
    exit 1
fi

echo "✓ Found training logs for both experiments"
echo ""

# Create output directory
OUTPUT_DIR="${ROOT}/results/comparison"
mkdir -p "${OUTPUT_DIR}"

# Generate the comparison plot
echo "Generating visualization..."
echo ""

cd "${ROOT}"

conda run -n change_splatting python scripts/plot_loss_curves.py \
    --csv "${BASELINE_DIR}/train_log.csv:baseline:#FF8C00" \
    --csv "${DBSCAN_DIR}/train_log.csv:dbscan_polynomial:#4B0082" \
    --window 500 \
    --out "${OUTPUT_DIR}/comparison_baseline_vs_dbscan.png"

echo ""
echo "================================================================================"
echo "✓ COMPARISON PLOT GENERATED!"
echo "Location: ${OUTPUT_DIR}/comparison_baseline_vs_dbscan.png"
echo "================================================================================"
echo ""
echo "Plot includes 3 panels:"
echo "  (a) Training Loss - with raw faint lines + smoothed bold lines"
echo "  (b) Number of Gaussians - comparing model size growth"  
echo "  (c) PSNR vs Iteration - visual quality improvement"
echo ""
echo "Color coding:"
echo "  • Orange (#FF8C00): baseline"
echo "  • Purple (#4B0082): dbscan_polynomial (new DBSCAN+Polynomial method)"
echo ""
echo "Interpretation guide:"
echo "  - Lower loss = better"
echo "  - Higher PSNR = better quality"
echo "  - Both methods should converge to similar number of Gaussians"
echo "================================================================================"
