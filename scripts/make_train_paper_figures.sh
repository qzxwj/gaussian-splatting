#!/usr/bin/env bash
# Rebuild T&T train paper figures: error_centers_train.png, tandt_baseline.png,
# tandt_baseline_improve1.png, and tandt_baseline_improve2.png.
# error_centers column order: baseline, +multi_cue_densify, +multi_cue_densify+causal residual compression.
set -euo pipefail

ROOT="/home/lsh/Data/xwj"
CS="${ROOT}/change-splatting"
LOCOGS="${ROOT}/LocoGS"
RDO="${ROOT}/RDO-Gaussian"
PY_CS="/home/lsh/Documents/miniconda3/envs/change_splatting/bin/python"
PY_LOCOGS="/home/lsh/Documents/miniconda3/envs/locogs/bin/python"
PY_RDO="/home/lsh/Documents/miniconda3/envs/rdo_gaussian/bin/python"

BASELINE_MODEL="${ROOT}/gaussian-splatting/outputs/tandt/train_seed0"
IMPROVEV1_MODEL="${CS}/outputs/tandt_train_densification_gpu7_20260828_155809"
FINAL_MODEL="${CS}/outputs/tandt_train_rrgs2_v3_causal_gpu1_20260829_080710"
# 12:00 train scene run; plotted as +three_axis_densify+RRGS2 on improve1.
CRGS1_TRAIN_MODEL="${CS}/outputs/tandt_train_causal_residual_gpu6_20260829_120023"
# Structure stage (iter <= 15000) of the GPU7 multi-cue run. Do not plot the
# post-15000 ECVQ loss: it is a different objective (~1e3) and would collapse
# the loss axis of the baseline / improve1 comparison.
IMPROVE2_MODEL="${CS}/outputs/tandt_train_densification_gpu7_20260828_001107"
# High-rate paper figures. Do not point at output_small/train_curves (LocoGS-Small)
# or output/tandt/train/rate5_curves (low-rate). Do not write into those model dirs.
LOCOGS_MODEL="${LOCOGS}/output/train_curves"
RDO_MODEL="${RDO}/output/tandt/train/rate0_curves"
SOURCE="${ROOT}/data/tandt/train"
LOCOGS_SOURCE="${LOCOGS}/data/tandt/train"

DUMP="${CS}/results/paper_viz/locogs_highrate_train_00001"
DUMP_RDO="${CS}/results/paper_viz/rdo_gaussian_highrate_train_00001"
ERROR_OUT="${CS}/results/paper_viz/error_centers_train"
CURVE_OUT="${CS}/results/comparison_train/tandt_baseline.png"
CURVE_OUT_IMPROVE1="${CS}/results/comparison_train/tandt_baseline_improve1.png"
CURVE_OUT_IMPROVE2="${CS}/results/comparison_train/tandt_baseline_improve2.png"

GPU="${GPU:-3}"

mkdir -p "${CS}/results/paper_viz" "${CS}/results/comparison_train"

echo "[1/4] export LocoGS view 00001 on GPU ${GPU}"
cd "${LOCOGS}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PY_LOCOGS}" scripts/export_paper_view.py \
  -s "${LOCOGS_SOURCE}" \
  -m "${LOCOGS_MODEL}" \
  --eval \
  --iteration -1 \
  --image_name 00001 \
  --gpu "${GPU}" \
  --out "${DUMP}"

echo "[2/4] export RDO-Gaussian view 00001 on GPU ${GPU}"
cd "${RDO}"
CUDA_VISIBLE_DEVICES="${GPU}" "${PY_RDO}" scripts/export_paper_view.py \
  -s "${SOURCE}" \
  -m "${RDO_MODEL}" \
  --eval \
  --iteration -1 \
  --image_name 00001 \
  --gpu "${GPU}" \
  --out "${DUMP_RDO}"

echo "[3/4] training curves"
cd "${CS}"
"${PY_CS}" scripts/plot_loss_curves.py \
  --csv "${BASELINE_MODEL}/train_metrics.csv:baseline:#FF8C00" \
  --csv "${IMPROVEV1_MODEL}/train_log.csv:improvev1:#4B0082" \
  --csv "${LOCOGS_MODEL}/train_log.csv:LocoGS:#42949E" \
  --csv "${RDO_MODEL}/train_log.csv:RDO-Gaussian:#0F4D92" \
  --window 500 \
  --out "${CURVE_OUT}"

echo "[3a/4] training curves baseline / +RRGS / +RRGS2"
"${PY_CS}" scripts/plot_loss_curves.py \
  --csv "${BASELINE_MODEL}/train_metrics.csv:baseline:#FF8C00" \
  --csv "${FINAL_MODEL}/train_log.csv:+three_axis_densify+RRGS:#0F4D92:dashed" \
  --csv "${CRGS1_TRAIN_MODEL}/train_log.csv:+three_axis_densify+RRGS2:#9A4D8E" \
  --window 500 \
  --out "${CURVE_OUT_IMPROVE1}"

echo "[3b/4] training curves baseline / improve1 / improve2 (structure <=15000)"
"${PY_CS}" scripts/plot_loss_curves.py \
  --csv "${BASELINE_MODEL}/train_metrics.csv:baseline:#FF8C00" \
  --csv "${IMPROVEV1_MODEL}/train_log.csv:improve1:#4B0082" \
  --csv "${IMPROVE2_MODEL}/train_log.csv:improve2:#0F4D92:15000" \
  --window 500 \
  --out "${CURVE_OUT_IMPROVE2}"

echo "[4/4] rendered view / L1 error / Gaussian centers"
cd "${CS}"
"${PY_CS}" scripts/visualize_error_and_centers.py \
  --gpu "${GPU}" \
  --baseline_model "${BASELINE_MODEL}" \
  --source_path "${SOURCE}" \
  --image_name 00001 \
  --ours_model "${IMPROVEV1_MODEL}:+multi_cue_densify" \
  --ours_model "${FINAL_MODEL}:+multi_cue_densify+causal residual compression" \
  --out "${ERROR_OUT}"

echo "done"
echo "  ${ERROR_OUT}.png"
echo "  ${CURVE_OUT}"
echo "  ${CURVE_OUT_IMPROVE1}"
echo "  ${CURVE_OUT_IMPROVE2}"
