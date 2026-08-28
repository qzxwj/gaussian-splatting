#!/usr/bin/env bash
# Two-GPU queue:
#   T&T:  truck then train (serial), prefer GPU_TANDT (default 7)
#   DB:   drjohnson then playroom (serial), GPU_DB (default 0)
# T&T waits for GPU 7 if busy, and will follow DB onto GPU 0 after that
# queue exits. GPU 6 is excluded by default (long-running foreign jobs).
# Each scene writes train_log.csv via train.py (loss, psnr, num_gaussians).
#
# Usage:
#   bash scripts/run_tandt_db_gpu06.sh
#   MODE=tandt bash scripts/run_tandt_db_gpu06.sh
#   MODE=db    bash scripts/run_tandt_db_gpu06.sh
# Env: GPU_TANDT, GPU_DB, MODE, WAIT_USED_MIB, EXCLUDE_GPUS (comma-separated extra excludes)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/outputs"
mkdir -p "${OUT}"

GPU_TANDT="${GPU_TANDT:-7}"
GPU_DB="${GPU_DB:-0}"
MODE="${MODE:-both}"

if [[ "${MODE}" == "both" || "${MODE}" == "tandt" ]]; then
    TANDT_EXCLUDE="6"
    if [[ -n "${EXCLUDE_GPUS:-}" ]]; then
        TANDT_EXCLUDE="${TANDT_EXCLUDE},${EXCLUDE_GPUS}"
    fi
    TANDT_LOG="${OUT}/tandt_gpu${GPU_TANDT}_queue.log"
    HOLD_GPU_PIDFILE="${OUT}/db_gpu${GPU_DB}_queue.pid" \
    HOLD_GPU_ID="${GPU_DB}" \
    nohup bash "${ROOT}/scripts/run_serial_scenes.sh" \
        "${GPU_TANDT}" "${TANDT_EXCLUDE}" \
        /home/lsh/Data/xwj/data/tandt/truck \
        /home/lsh/Data/xwj/data/tandt/train \
        > "${TANDT_LOG}" 2>&1 &
    TANDT_PID=$!
    echo "T&T queue PID=${TANDT_PID} prefer_gpu=${GPU_TANDT} log=${TANDT_LOG}"
    echo "${TANDT_PID}" > "${OUT}/tandt_queue.pid"
fi

if [[ "${MODE}" == "both" || "${MODE}" == "db" ]]; then
    DB_EXCLUDE="6"
    if [[ -n "${EXCLUDE_GPUS:-}" ]]; then
        DB_EXCLUDE="${DB_EXCLUDE},${EXCLUDE_GPUS}"
    fi
    DB_LOG="${OUT}/db_gpu${GPU_DB}_queue.log"
    nohup bash "${ROOT}/scripts/run_serial_scenes.sh" \
        "${GPU_DB}" "${DB_EXCLUDE}" \
        /home/lsh/Data/xwj/data/blending/drjohnson \
        /home/lsh/Data/xwj/data/blending/playroom \
        > "${DB_LOG}" 2>&1 &
    DB_PID=$!
    echo "DB  queue PID=${DB_PID} prefer_gpu=${GPU_DB} log=${DB_LOG}"
    echo "${DB_PID}" > "${OUT}/db_queue.pid"
fi
