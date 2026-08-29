#!/usr/bin/env bash
# Run the final method on the four evaluation scenes.
# Four-scene 0--30000 end-to-end training and CRGS1 evaluation.
# Scenes: tandt/train, tandt/truck, blending/drjohnson, blending/playroom.
# Picks the 4 GPUs with the lowest used memory. No start checkpoint.
# drjohnson retries on another card if the first attempt CUDA-OOMs.
#
# Example:
#   bash scripts/run_four_scene_evaluation.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/lsh/Documents/miniconda3/envs/change_splatting/bin/python}"
MAX_USED_MIB="${MAX_USED_MIB:-12288}"
WAIT_USED_MIB="${WAIT_USED_MIB:-${MAX_USED_MIB}}"
SLEEP_SEC="${SLEEP_SEC:-15}"

TRAIN_DATA="${TRAIN_DATA:-/home/lsh/Data/xwj/data/tandt/train}"
TRUCK_DATA="${TRUCK_DATA:-/home/lsh/Data/xwj/data/tandt/truck}"
DRJOHNSON_DATA="${DRJOHNSON_DATA:-/home/lsh/Data/xwj/data/blending/drjohnson}"
PLAYROOM_DATA="${PLAYROOM_DATA:-/home/lsh/Data/xwj/data/blending/playroom}"

LAUNCH_JSON="${LAUNCH_JSON:-${ROOT}/outputs/four_scene_causal_residual_launch.json}"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "${ROOT}/outputs"

for data in "${TRAIN_DATA}" "${TRUCK_DATA}" "${DRJOHNSON_DATA}" "${PLAYROOM_DATA}"; do
  if [[ ! -d "${data}/sparse" || ! -d "${data}/images" ]]; then
    echo "Invalid scene directory: ${data}" >&2
    exit 1
  fi
done

echo "=== GPU status ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv

pick_four_gpus() {
  local needed=4
  while true; do
    local ids=()
    while IFS= read -r idx; do
      ids+=("${idx}")
    done < <(
      nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F',' -v cap="${MAX_USED_MIB}" '{
            gsub(/ /,"",$1); gsub(/ /,"",$2); used=int($2);
            if (used <= cap) print used, $1
          }' \
        | sort -n \
        | awk '{print $2}' \
        | head -n "${needed}"
    )
    if [[ "${#ids[@]}" -ge "${needed}" ]]; then
      echo "${ids[*]}"
      return 0
    fi
    echo "[$(date '+%F %T')] waiting for ${needed} GPUs with used<=${MAX_USED_MIB} MiB (have ${#ids[@]})" >&2
    sleep "${SLEEP_SEC}"
  done
}

GPU_LIST_STR="$(pick_four_gpus)"
read -r -a GPU_LIST <<< "${GPU_LIST_STR}"

# Assign largest scene to the emptiest card: drjohnson, playroom, truck, train.
GPU_DRJOHNSON="${GPU_DRJOHNSON:-${GPU_LIST[0]}}"
GPU_PLAYROOM="${GPU_PLAYROOM:-${GPU_LIST[1]}}"
GPU_TRUCK="${GPU_TRUCK:-${GPU_LIST[2]}}"
GPU_TRAIN="${GPU_TRAIN:-${GPU_LIST[3]}}"

echo "GPU map: drjohnson=${GPU_DRJOHNSON} playroom=${GPU_PLAYROOM} truck=${GPU_TRUCK} train=${GPU_TRAIN}"
echo "START_CHECKPOINT is empty; training from iteration 0."

launch_one() {
  local scene="$1"
  local gpu="$2"
  local data="$3"
  local outer_log="${ROOT}/outputs/${scene}_causal_residual_outer.log"
  : > "${outer_log}"
  nohup env \
    PYTHON_BIN="${PYTHON_BIN}" \
    GPU_ID="${gpu}" \
    DATA_DIR="${data}" \
    START_CHECKPOINT="" \
    bash "${ROOT}/scripts/run_end_to_end_scene.sh" \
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
  for i in $(seq 1 90); do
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

launch_drjohnson_with_oom_queue() {
  local preferred_gpu="$1"
  local data="$2"
  local wrapper_log="${ROOT}/outputs/drjohnson_causal_residual_wrapper.log"
  local outer_log="${ROOT}/outputs/drjohnson_causal_residual_outer.log"
  local pidfile="${ROOT}/outputs/drjohnson_causal_residual_wrapper.pid"
  : > "${wrapper_log}"

  nohup bash -c "
    set -euo pipefail
    ROOT='${ROOT}'
    PYTHON_BIN='${PYTHON_BIN}'
    DATA='${data}'
    PREFERRED='${preferred_gpu}'
    OUTER='${outer_log}'
    WRAP='${wrapper_log}'
    TRAIN_PID='${TRAIN_PID}'
    PLAYROOM_PID='${PLAYROOM_PID}'
    TRUCK_PID='${TRUCK_PID}'
    GPU_TRAIN='${GPU_TRAIN}'
    GPU_PLAYROOM='${GPU_PLAYROOM}'
    GPU_TRUCK='${GPU_TRUCK}'
    WAIT_USED_MIB='${WAIT_USED_MIB}'
    SLEEP_SEC='${SLEEP_SEC}'

    attempt_one() {
      local gpu=\"\$1\"
      : > \"\${OUTER}\"
      echo \"[\$(date '+%F %T')] launching drjohnson on GPU \${gpu}\" | tee -a \"\${WRAP}\"
      env PYTHON_BIN=\"\${PYTHON_BIN}\" GPU_ID=\"\${gpu}\" DATA_DIR=\"\${DATA}\" \
        START_CHECKPOINT=\"\" \
        bash \"\${ROOT}/scripts/run_end_to_end_scene.sh\" >> \"\${OUTER}\" 2>&1
    }

    job_alive() {
      local pid=\"\$1\"
      [[ -n \"\${pid}\" ]] && kill -0 \"\${pid}\" 2>/dev/null
    }

    exclude_busy() {
      local out=()
      if job_alive \"\${TRAIN_PID}\"; then out+=(\"\${GPU_TRAIN}\"); fi
      if job_alive \"\${PLAYROOM_PID}\"; then out+=(\"\${GPU_PLAYROOM}\"); fi
      if job_alive \"\${TRUCK_PID}\"; then out+=(\"\${GPU_TRUCK}\"); fi
      echo \"\${out[*]}\"
    }

    if attempt_one \"\${PREFERRED}\"; then
      echo \"[\$(date '+%F %T')] drjohnson finished on GPU \${PREFERRED}\" | tee -a \"\${WRAP}\"
      exit 0
    fi
    status=\$?
    if ! grep -qiE 'out of memory|cuda oom|cublas_status_alloc_failed' \"\${OUTER}\" 2>/dev/null; then
      echo \"[\$(date '+%F %T')] drjohnson failed on GPU \${PREFERRED} status=\${status} (not OOM)\" | tee -a \"\${WRAP}\"
      exit \"\${status}\"
    fi
    echo \"[\$(date '+%F %T')] drjohnson OOM on GPU \${PREFERRED}; queueing\" | tee -a \"\${WRAP}\"
    export WAIT_USED_MIB SLEEP_SEC
    while true; do
      busy=\$(exclude_busy)
      if [[ -n \"\${busy}\" ]]; then
        GPU_ID=\$(bash \"\${ROOT}/scripts/wait_and_pick_gpu.sh\" \"\${PREFERRED}\" -- \${busy})
      else
        GPU_ID=\$(bash \"\${ROOT}/scripts/wait_and_pick_gpu.sh\" \"\${PREFERRED}\")
      fi
      echo \"[\$(date '+%F %T')] retrying drjohnson on GPU \${GPU_ID}\" | tee -a \"\${WRAP}\"
      if attempt_one \"\${GPU_ID}\"; then
        echo \"[\$(date '+%F %T')] drjohnson finished on GPU \${GPU_ID}\" | tee -a \"\${WRAP}\"
        exit 0
      fi
      status=\$?
      if grep -qiE 'out of memory|cuda oom|cublas_status_alloc_failed' \"\${OUTER}\" 2>/dev/null; then
        echo \"[\$(date '+%F %T')] drjohnson OOM again on GPU \${GPU_ID}; continue queue\" | tee -a \"\${WRAP}\"
        continue
      fi
      echo \"[\$(date '+%F %T')] drjohnson failed on GPU \${GPU_ID} status=\${status}\" | tee -a \"\${WRAP}\"
      exit \"\${status}\"
    done
  " >> "${wrapper_log}" 2>&1 &
  local wpid=$!
  disown "${wpid}" || true
  echo "${wpid}" > "${pidfile}"
  echo "${wpid}"
}

PLAYROOM_PID="$(launch_one playroom "${GPU_PLAYROOM}" "${PLAYROOM_DATA}")"
TRUCK_PID="$(launch_one truck "${GPU_TRUCK}" "${TRUCK_DATA}")"
TRAIN_PID="$(launch_one train "${GPU_TRAIN}" "${TRAIN_DATA}")"
DRJOHNSON_WRAPPER_PID="$(launch_drjohnson_with_oom_queue "${GPU_DRJOHNSON}" "${DRJOHNSON_DATA}")"

PLAYROOM_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/playroom_causal_residual_outer.log" "${PLAYROOM_PID}")"
TRUCK_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/truck_causal_residual_outer.log" "${TRUCK_PID}")"
TRAIN_RUN_DIR="$(wait_run_dir "${ROOT}/outputs/train_causal_residual_outer.log" "${TRAIN_PID}")"
DRJOHNSON_RUN_DIR=""
if wait_run_dir "${ROOT}/outputs/drjohnson_causal_residual_outer.log" "${DRJOHNSON_WRAPPER_PID}" > /tmp/drjohnson_crgs1_run_dir.txt 2>/tmp/drjohnson_crgs1_run_dir.err; then
  DRJOHNSON_RUN_DIR="$(cat /tmp/drjohnson_crgs1_run_dir.txt)"
else
  echo "drjohnson RUN_DIR not ready yet (may be OOM-queueing). Wrapper log:" >&2
  cat "${ROOT}/outputs/drjohnson_causal_residual_wrapper.log" >&2 || true
  cat /tmp/drjohnson_crgs1_run_dir.err >&2 || true
fi

"${PYTHON_BIN}" - "${LAUNCH_JSON}" \
  "${STAMP}" \
  "${GPU_TRAIN}" "${TRAIN_PID}" "${TRAIN_RUN_DIR}" "${TRAIN_DATA}" \
  "${GPU_PLAYROOM}" "${PLAYROOM_PID}" "${PLAYROOM_RUN_DIR}" "${PLAYROOM_DATA}" \
  "${GPU_TRUCK}" "${TRUCK_PID}" "${TRUCK_RUN_DIR}" "${TRUCK_DATA}" \
  "${GPU_DRJOHNSON}" "${DRJOHNSON_WRAPPER_PID}" "${DRJOHNSON_RUN_DIR}" "${DRJOHNSON_DATA}" \
  <<'PY'
import json, os, sys, time

path = sys.argv[1]
stamp = sys.argv[2]
gpu_train, train_pid, train_run, train_data = sys.argv[3:7]
gpu_play, play_pid, play_run, play_data = sys.argv[7:11]
gpu_truck, truck_pid, truck_run, truck_data = sys.argv[11:15]
gpu_drj, drj_pid, drj_run, drj_data = sys.argv[15:19]
outdir = os.path.dirname(path)
payload = {
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "stamp": stamp,
    "format": "end_to_end_compression_launch",
    "version": 1,
    "geometry_model": "causal_geometry_residuals",
    "appearance_model": "causal_sh_residuals",
    "from_scratch": True,
    "train": {
        "gpu": int(gpu_train),
        "pid": int(train_pid),
        "run_dir": train_run or None,
        "data": train_data,
        "outer_log": os.path.join(outdir, "train_causal_residual_outer.log"),
    },
    "playroom": {
        "gpu": int(gpu_play),
        "pid": int(play_pid),
        "run_dir": play_run or None,
        "data": play_data,
        "outer_log": os.path.join(outdir, "playroom_causal_residual_outer.log"),
    },
    "truck": {
        "gpu": int(gpu_truck),
        "pid": int(truck_pid),
        "run_dir": truck_run or None,
        "data": truck_data,
        "outer_log": os.path.join(outdir, "truck_causal_residual_outer.log"),
    },
    "drjohnson": {
        "gpu": int(gpu_drj),
        "pid": int(drj_pid),
        "run_dir": drj_run or None,
        "data": drj_data,
        "outer_log": os.path.join(outdir, "drjohnson_causal_residual_outer.log"),
        "wrapper_log": os.path.join(outdir, "drjohnson_causal_residual_wrapper.log"),
        "wrapper_pid": int(drj_pid),
    },
}
os.makedirs(outdir, exist_ok=True)
with open(path, "w", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2)
print("Wrote", path)
PY

echo "LAUNCH_JSON=${LAUNCH_JSON}"
echo "TRAIN pid=${TRAIN_PID} GPU=${GPU_TRAIN} RUN_DIR=${TRAIN_RUN_DIR}"
echo "TRUCK pid=${TRUCK_PID} GPU=${GPU_TRUCK} RUN_DIR=${TRUCK_RUN_DIR}"
echo "PLAYROOM pid=${PLAYROOM_PID} GPU=${GPU_PLAYROOM} RUN_DIR=${PLAYROOM_RUN_DIR}"
echo "DRJOHNSON wrapper_pid=${DRJOHNSON_WRAPPER_PID} GPU=${GPU_DRJOHNSON} RUN_DIR=${DRJOHNSON_RUN_DIR:-pending_or_queued}"
echo "Jobs launched in background."
