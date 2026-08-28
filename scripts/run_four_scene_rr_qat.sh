#!/usr/bin/env bash
# Four-scene FOUR_STATE + RRGS3 quality QAT, resumed from chkpnt15000.pth.
# Uses scripts/run_three_axis_scene.sh. Default GPUs: 7=train, 0=playroom, 6=drjohnson, 2=truck.
# Truck is launched on GPU 2 first; on CUDA OOM it queues until another card frees.
#
# Example:
#   bash scripts/run_four_scene_rr_qat.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

export FOUR_STATE="${FOUR_STATE:-1}"
export RR_QAT="${RR_QAT:-1}"
export RR_CODEC="${RR_CODEC:-rrgs3}"
export RR_PRESET="${RR_PRESET:-quality}"
export RR_QAT_MAX_INITIAL_PSNR_DROP="${RR_QAT_MAX_INITIAL_PSNR_DROP:-1.0}"

GPU_TRAIN="${GPU_TRAIN:-7}"
GPU_PLAYROOM="${GPU_PLAYROOM:-0}"
GPU_DRJOHNSON="${GPU_DRJOHNSON:-6}"
GPU_TRUCK="${GPU_TRUCK:-2}"

TRAIN_DATA="${TRAIN_DATA:-/home/lsh/Data/xwj/data/tandt/train}"
TRUCK_DATA="${TRUCK_DATA:-/home/lsh/Data/xwj/data/tandt/truck}"
DRJOHNSON_DATA="${DRJOHNSON_DATA:-/home/lsh/Data/xwj/data/blending/drjohnson}"
PLAYROOM_DATA="${PLAYROOM_DATA:-/home/lsh/Data/xwj/data/blending/playroom}"

TRAIN_CKPT="${TRAIN_CKPT:-${ROOT}/outputs/tandt_train_three_axis_gpu7_20260828_001107/chkpnt15000.pth}"
TRUCK_CKPT="${TRUCK_CKPT:-${ROOT}/outputs/tandt_truck_three_axis_gpu0_20260827_234443/chkpnt15000.pth}"
DRJOHNSON_CKPT="${DRJOHNSON_CKPT:-${ROOT}/outputs/blending_drjohnson_three_axis_gpu0_20260827_225659/chkpnt15000.pth}"
PLAYROOM_CKPT="${PLAYROOM_CKPT:-${ROOT}/outputs/blending_playroom_three_axis_gpu0_20260827_232156/chkpnt15000.pth}"

LAUNCH_JSON="${LAUNCH_JSON:-${ROOT}/outputs/four_scene_rr_qat_launch.json}"
mkdir -p "${ROOT}/outputs"

for ckpt in "${TRAIN_CKPT}" "${TRUCK_CKPT}" "${DRJOHNSON_CKPT}" "${PLAYROOM_CKPT}"; do
    if [[ ! -f "${ckpt}" ]]; then
        echo "Missing checkpoint: ${ckpt}" >&2
        exit 1
    fi
done

echo "=== GPU status ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo "FOUR_STATE=${FOUR_STATE} RR_QAT=${RR_QAT} RR_CODEC=${RR_CODEC} RR_PRESET=${RR_PRESET} RR_QAT_MAX_INITIAL_PSNR_DROP=${RR_QAT_MAX_INITIAL_PSNR_DROP}"
echo "GPU map: train=${GPU_TRAIN} playroom=${GPU_PLAYROOM} drjohnson=${GPU_DRJOHNSON} truck=${GPU_TRUCK}"

launch_one() {
    local scene="$1"
    local gpu="$2"
    local data="$3"
    local ckpt="$4"
    local outer_log="${ROOT}/outputs/${scene}_rr_qat_outer.log"
    : > "${outer_log}"
    nohup env \
        GPU_ID="${gpu}" \
        DATA_DIR="${data}" \
        START_CHECKPOINT="${ckpt}" \
        FOUR_STATE="${FOUR_STATE}" \
        RR_QAT="${RR_QAT}" \
        RR_CODEC="${RR_CODEC}" \
        RR_PRESET="${RR_PRESET}" \
        RR_QAT_MAX_INITIAL_PSNR_DROP="${RR_QAT_MAX_INITIAL_PSNR_DROP}" \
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
    for i in $(seq 1 60); do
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

# Truck wrapper: try GPU_TRUCK first. On CUDA OOM, wait for another GPU and retry.
launch_truck_with_oom_queue() {
    local preferred_gpu="$1"
    local data="$2"
    local ckpt="$3"
    local wrapper_log="${ROOT}/outputs/truck_rr_qat_wrapper.log"
    local outer_log="${ROOT}/outputs/truck_rr_qat_outer.log"
    local pidfile="${ROOT}/outputs/truck_rr_qat_wrapper.pid"
    : > "${wrapper_log}"

    nohup bash -c "
        set -euo pipefail
        ROOT='${ROOT}'
        DATA='${data}'
        CKPT='${ckpt}'
        PREFERRED='${preferred_gpu}'
        FOUR_STATE='${FOUR_STATE}'
        RR_QAT='${RR_QAT}'
        RR_CODEC='${RR_CODEC}'
        RR_PRESET='${RR_PRESET}'
        RR_QAT_MAX_INITIAL_PSNR_DROP='${RR_QAT_MAX_INITIAL_PSNR_DROP}'
        OUTER='${outer_log}'
        WRAP='${wrapper_log}'
        TRAIN_PID='${TRAIN_PID}'
        PLAYROOM_PID='${PLAYROOM_PID}'
        DRJOHNSON_PID='${DRJOHNSON_PID}'
        GPU_TRAIN='${GPU_TRAIN}'
        GPU_PLAYROOM='${GPU_PLAYROOM}'
        GPU_DRJOHNSON='${GPU_DRJOHNSON}'

        attempt_one() {
            local gpu=\"\$1\"
            : > \"\${OUTER}\"
            echo \"[\$(date +%F\ %T)] launching truck on GPU \${gpu}\" | tee -a \"\${WRAP}\"
            env GPU_ID=\"\${gpu}\" DATA_DIR=\"\${DATA}\" START_CHECKPOINT=\"\${CKPT}\" \
                FOUR_STATE=\"\${FOUR_STATE}\" RR_QAT=\"\${RR_QAT}\" RR_CODEC=\"\${RR_CODEC}\" RR_PRESET=\"\${RR_PRESET}\" \
                RR_QAT_MAX_INITIAL_PSNR_DROP=\"\${RR_QAT_MAX_INITIAL_PSNR_DROP}\" \
                bash \"\${ROOT}/scripts/run_three_axis_scene.sh\" >> \"\${OUTER}\" 2>&1
        }

        job_alive() {
            local pid=\"\$1\"
            [[ -n \"\${pid}\" ]] && kill -0 \"\${pid}\" 2>/dev/null
        }

        exclude_busy() {
            local out=()
            if job_alive \"\${TRAIN_PID}\"; then out+=(\"\${GPU_TRAIN}\"); fi
            if job_alive \"\${PLAYROOM_PID}\"; then out+=(\"\${GPU_PLAYROOM}\"); fi
            if job_alive \"\${DRJOHNSON_PID}\"; then out+=(\"\${GPU_DRJOHNSON}\"); fi
            echo \"\${out[*]}\"
        }

        if attempt_one \"\${PREFERRED}\"; then
            echo \"[\$(date +%F\ %T)] truck finished on GPU \${PREFERRED}\" | tee -a \"\${WRAP}\"
            exit 0
        fi
        status=\$?
        if ! grep -qiE 'out of memory|cuda oom|cublas_status_alloc_failed' \"\${OUTER}\" 2>/dev/null; then
            echo \"[\$(date +%F\ %T)] truck failed on GPU \${PREFERRED} status=\${status} (not OOM)\" | tee -a \"\${WRAP}\"
            exit \"\${status}\"
        fi
        echo \"[\$(date +%F\ %T)] truck OOM on GPU \${PREFERRED}; queueing\" | tee -a \"\${WRAP}\"
        export WAIT_USED_MIB=\"\${WAIT_USED_MIB:-3072}\"
        export SLEEP_SEC=\"\${SLEEP_SEC:-30}\"
        while true; do
            busy=\$(exclude_busy)
            if [[ -n \"\${busy}\" ]]; then
                # Prefer the original card if it frees; otherwise wait for a finished sibling GPU.
                GPU_ID=\$(bash \"\${ROOT}/scripts/wait_and_pick_gpu.sh\" \"\${PREFERRED}\" -- \${busy})
            else
                GPU_ID=\$(bash \"\${ROOT}/scripts/wait_and_pick_gpu.sh\" \"\${PREFERRED}\")
            fi
            echo \"[\$(date +%F\ %T)] retrying truck on GPU \${GPU_ID}\" | tee -a \"\${WRAP}\"
            if attempt_one \"\${GPU_ID}\"; then
                echo \"[\$(date +%F\ %T)] truck finished on GPU \${GPU_ID}\" | tee -a \"\${WRAP}\"
                exit 0
            fi
            status=\$?
            if grep -qiE 'out of memory|cuda oom|cublas_status_alloc_failed' \"\${OUTER}\" 2>/dev/null; then
                echo \"[\$(date +%F\ %T)] truck OOM again on GPU \${GPU_ID}; continue queue\" | tee -a \"\${WRAP}\"
                continue
            fi
            echo \"[\$(date +%F\ %T)] truck failed on GPU \${GPU_ID} status=\${status}\" | tee -a \"\${WRAP}\"
            exit \"\${status}\"
        done
    " >> "${wrapper_log}" 2>&1 &
    local wpid=$!
    disown "${wpid}" || true
    echo "${wpid}" > "${pidfile}"
    echo "${wpid}"
}

TRAIN_PID="$(launch_one train "${GPU_TRAIN}" "${TRAIN_DATA}" "${TRAIN_CKPT}")"
PLAYROOM_PID="$(launch_one playroom "${GPU_PLAYROOM}" "${PLAYROOM_DATA}" "${PLAYROOM_CKPT}")"
DRJOHNSON_PID="$(launch_one drjohnson "${GPU_DRJOHNSON}" "${DRJOHNSON_DATA}" "${DRJOHNSON_CKPT}")"
TRUCK_WRAPPER_PID="$(launch_truck_with_oom_queue "${GPU_TRUCK}" "${TRUCK_DATA}" "${TRUCK_CKPT}")"

TRAIN_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/train_rr_qat_outer.log" "${TRAIN_PID}")"
PLAYROOM_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/playroom_rr_qat_outer.log" "${PLAYROOM_PID}")"
DRJOHNSON_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/drjohnson_rr_qat_outer.log" "${DRJOHNSON_PID}")"
TRUCK_RUN_DIR=""
if wait_run_dir "${ROOT}/outputs/truck_rr_qat_outer.log" "${TRUCK_WRAPPER_PID}" > /tmp/truck_run_dir.txt 2>/tmp/truck_run_dir.err; then
    TRUCK_RUN_DIR="$(cat /tmp/truck_run_dir.txt)"
else
    echo "Truck RUN_DIR not ready yet (may be OOM-queueing). Wrapper log:" >&2
    cat "${ROOT}/outputs/truck_rr_qat_wrapper.log" >&2 || true
    cat /tmp/truck_run_dir.err >&2 || true
fi

python - "${LAUNCH_JSON}" <<PY
import json, os, time
path = ${LAUNCH_JSON@Q}
outdir = os.path.dirname(path)
payload = {
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "four_state": ${FOUR_STATE@Q},
    "rr_qat": ${RR_QAT@Q},
    "rr_codec": ${RR_CODEC@Q},
    "rr_preset": ${RR_PRESET@Q},
    "rr_qat_max_initial_psnr_drop": ${RR_QAT_MAX_INITIAL_PSNR_DROP@Q},
    "train": {
        "gpu": int(${GPU_TRAIN@Q}),
        "pid": int(${TRAIN_PID@Q}),
        "run_dir": ${TRAIN_RUN_DIR@Q} or None,
        "data": ${TRAIN_DATA@Q},
        "checkpoint": ${TRAIN_CKPT@Q},
        "outer_log": os.path.join(outdir, "train_rr_qat_outer.log"),
    },
    "playroom": {
        "gpu": int(${GPU_PLAYROOM@Q}),
        "pid": int(${PLAYROOM_PID@Q}),
        "run_dir": ${PLAYROOM_RUN_DIR@Q} or None,
        "data": ${PLAYROOM_DATA@Q},
        "checkpoint": ${PLAYROOM_CKPT@Q},
        "outer_log": os.path.join(outdir, "playroom_rr_qat_outer.log"),
    },
    "drjohnson": {
        "gpu": int(${GPU_DRJOHNSON@Q}),
        "pid": int(${DRJOHNSON_PID@Q}),
        "run_dir": ${DRJOHNSON_RUN_DIR@Q} or None,
        "data": ${DRJOHNSON_DATA@Q},
        "checkpoint": ${DRJOHNSON_CKPT@Q},
        "outer_log": os.path.join(outdir, "drjohnson_rr_qat_outer.log"),
    },
    "truck": {
        "gpu": int(${GPU_TRUCK@Q}),
        "pid": int(${TRUCK_WRAPPER_PID@Q}),
        "run_dir": ${TRUCK_RUN_DIR@Q} or None,
        "data": ${TRUCK_DATA@Q},
        "checkpoint": ${TRUCK_CKPT@Q},
        "outer_log": os.path.join(outdir, "truck_rr_qat_outer.log"),
        "wrapper_log": os.path.join(outdir, "truck_rr_qat_wrapper.log"),
        "wrapper_pid": int(${TRUCK_WRAPPER_PID@Q}),
    },
}
os.makedirs(outdir, exist_ok=True)
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
print("Wrote", path)
PY

echo "LAUNCH_JSON=${LAUNCH_JSON}"
echo "TRAIN pid=${TRAIN_PID} GPU=${GPU_TRAIN} RUN_DIR=${TRAIN_RUN_DIR}"
echo "PLAYROOM pid=${PLAYROOM_PID} GPU=${GPU_PLAYROOM} RUN_DIR=${PLAYROOM_RUN_DIR}"
echo "DRJOHNSON pid=${DRJOHNSON_PID} GPU=${GPU_DRJOHNSON} RUN_DIR=${DRJOHNSON_RUN_DIR}"
echo "TRUCK wrapper_pid=${TRUCK_WRAPPER_PID} GPU=${GPU_TRUCK} RUN_DIR=${TRUCK_RUN_DIR:-pending_or_queued}"
echo "Jobs launched in background."
