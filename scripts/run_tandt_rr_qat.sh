#!/usr/bin/env bash
# Tanks and Temples train + truck: FOUR_STATE + RR_QAT end-to-end compression.
# Uses scripts/run_three_axis_scene.sh. Two free GPUs run in parallel; one GPU is serial.
#
# Example:
#   FOUR_STATE=1 RR_QAT=1 RR_PRESET=quality GPU_TRAIN=0 GPU_TRUCK=3 \
#     bash scripts/run_tandt_rr_qat.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

export FOUR_STATE="${FOUR_STATE:-1}"
export RR_QAT="${RR_QAT:-1}"
export RR_PRESET="${RR_PRESET:-quality}"

TRAIN_DATA="${TRAIN_DATA:-/home/lsh/Data/xwj/data/tandt/train}"
TRUCK_DATA="${TRUCK_DATA:-/home/lsh/Data/xwj/data/tandt/truck}"
FREE_MEM_THRESHOLD_MB="${FREE_MEM_THRESHOLD_MB:-1024}"
LAUNCH_JSON="${LAUNCH_JSON:-${ROOT}/outputs/tandt_rr_qat_launch.json}"
mkdir -p "${ROOT}/outputs"

if [[ ! -d "${TRAIN_DATA}/sparse" || ! -d "${TRAIN_DATA}/images" ]]; then
    echo "Invalid train scene: ${TRAIN_DATA}" >&2
    exit 1
fi
if [[ ! -d "${TRUCK_DATA}/sparse" || ! -d "${TRUCK_DATA}/images" ]]; then
    echo "Invalid truck scene: ${TRUCK_DATA}" >&2
    exit 1
fi

list_free_gpus() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' -v th="${FREE_MEM_THRESHOLD_MB}" '{
            gsub(/ /, "", $1); gsub(/ /, "", $2);
            if (($2 + 0) < th) print $1
        }'
}

echo "=== GPU status ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

mapfile -t FREE_GPUS < <(list_free_gpus)
echo "Free GPUs (used < ${FREE_MEM_THRESHOLD_MB} MiB): ${FREE_GPUS[*]:-none}"

if [[ -n "${GPU_TRAIN:-}" && -n "${GPU_TRUCK:-}" ]]; then
    MODE="parallel"
    echo "Using GPU_TRAIN=${GPU_TRAIN} GPU_TRUCK=${GPU_TRUCK} from environment"
elif [[ "${#FREE_GPUS[@]}" -ge 2 ]]; then
    MODE="parallel"
    GPU_TRAIN="${FREE_GPUS[0]}"
    GPU_TRUCK="${FREE_GPUS[1]}"
    echo "Auto-selected GPU_TRAIN=${GPU_TRAIN} GPU_TRUCK=${GPU_TRUCK}"
elif [[ "${#FREE_GPUS[@]}" -eq 1 ]]; then
    MODE="serial"
    GPU_TRAIN="${FREE_GPUS[0]}"
    GPU_TRUCK="${FREE_GPUS[0]}"
    echo "Only one free GPU; serial on GPU ${GPU_TRAIN}"
else
    echo "No free GPU with used memory < ${FREE_MEM_THRESHOLD_MB} MiB" >&2
    nvidia-smi
    exit 1
fi

launch_one() {
    local scene="$1"
    local gpu="$2"
    local data="$3"
    local outer_log="${ROOT}/outputs/tandt_${scene}_rr_qat_outer.log"
    : > "${outer_log}"
    nohup env \
        GPU_ID="${gpu}" \
        DATA_DIR="${data}" \
        FOUR_STATE="${FOUR_STATE}" \
        RR_QAT="${RR_QAT}" \
        RR_PRESET="${RR_PRESET}" \
        bash "${ROOT}/scripts/run_three_axis_scene.sh" \
        >> "${outer_log}" 2>&1 &
    local pid=$!
    disown "${pid}" || true
    echo "${pid}"
}

wait_run_dir() {
    local outer_log="$1"
    local pid="$2"
    local run_dir=""
    local i
    for i in $(seq 1 40); do
        if grep -q '^RUN_DIR=' "${outer_log}" 2>/dev/null; then
            run_dir="$(grep '^RUN_DIR=' "${outer_log}" | head -1 | cut -d= -f2-)"
            echo "${run_dir}"
            return 0
        fi
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "Job pid=${pid} exited before printing RUN_DIR. Log:" >&2
            cat "${outer_log}" >&2
            return 1
        fi
        sleep 0.5
    done
    echo "Timed out waiting for RUN_DIR in ${outer_log}" >&2
    cat "${outer_log}" >&2
    return 1
}

echo "FOUR_STATE=${FOUR_STATE} RR_QAT=${RR_QAT} RR_PRESET=${RR_PRESET} MODE=${MODE}"

if [[ "${MODE}" == "parallel" ]]; then
    TRAIN_PID="$(launch_one train "${GPU_TRAIN}" "${TRAIN_DATA}")"
    TRUCK_PID="$(launch_one truck "${GPU_TRUCK}" "${TRUCK_DATA}")"
    TRAIN_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/tandt_train_rr_qat_outer.log" "${TRAIN_PID}")"
    TRUCK_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/tandt_truck_rr_qat_outer.log" "${TRUCK_PID}")"
else
    SERIAL_LOG="${ROOT}/outputs/tandt_rr_qat_serial_outer.log"
    : > "${SERIAL_LOG}"
    nohup bash -c "
        set -euo pipefail
        export FOUR_STATE='${FOUR_STATE}' RR_QAT='${RR_QAT}' RR_PRESET='${RR_PRESET}'
        export GPU_ID='${GPU_TRAIN}' DATA_DIR='${TRAIN_DATA}'
        bash '${ROOT}/scripts/run_three_axis_scene.sh'
        export GPU_ID='${GPU_TRUCK}' DATA_DIR='${TRUCK_DATA}'
        bash '${ROOT}/scripts/run_three_axis_scene.sh'
    " >> "${SERIAL_LOG}" 2>&1 &
    TRAIN_PID=$!
    TRUCK_PID="${TRAIN_PID}"
    disown "${TRAIN_PID}" || true
    TRAIN_RUN_DIR="$(wait_run_dir "${SERIAL_LOG}" "${TRAIN_PID}")"
    TRUCK_RUN_DIR=""
fi

python - "${LAUNCH_JSON}" "${MODE}" "${GPU_TRAIN}" "${GPU_TRUCK}" \
    "${TRAIN_PID}" "${TRUCK_PID}" "${TRAIN_RUN_DIR}" "${TRUCK_RUN_DIR}" \
    "${TRAIN_DATA}" "${TRUCK_DATA}" "${FOUR_STATE}" "${RR_QAT}" "${RR_PRESET}" <<'PY'
import json, os, sys, time
path = sys.argv[1]
payload = {
    "mode": sys.argv[2],
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "four_state": sys.argv[11],
    "rr_qat": sys.argv[12],
    "rr_preset": sys.argv[13],
    "train": {
        "gpu": int(sys.argv[3]),
        "pid": int(sys.argv[5]),
        "run_dir": sys.argv[7],
        "data": sys.argv[9],
        "outer_log": os.path.join(os.path.dirname(path), "tandt_train_rr_qat_outer.log"),
    },
    "truck": {
        "gpu": int(sys.argv[4]),
        "pid": int(sys.argv[6]),
        "run_dir": sys.argv[8] or None,
        "data": sys.argv[10],
        "outer_log": os.path.join(os.path.dirname(path), "tandt_truck_rr_qat_outer.log"),
    },
}
if payload["mode"] == "serial":
    payload["train"]["outer_log"] = os.path.join(os.path.dirname(path), "tandt_rr_qat_serial_outer.log")
    payload["truck"]["outer_log"] = payload["train"]["outer_log"]
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
print("Wrote", path)
PY

echo "LAUNCH_JSON=${LAUNCH_JSON}"
echo "TRAIN pid=${TRAIN_PID} GPU=${GPU_TRAIN} RUN_DIR=${TRAIN_RUN_DIR}"
echo "TRUCK pid=${TRUCK_PID} GPU=${GPU_TRUCK} RUN_DIR=${TRUCK_RUN_DIR:-pending_serial}"
echo "Jobs launched in background. Do not wait for 30k training here."
