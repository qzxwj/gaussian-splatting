#!/usr/bin/env bash
# Wait until some GPU has used memory <= WAIT_USED_MIB, then print its index.
# Prefers the first argument when that card also qualifies.
# Extra excluded GPU indices may follow after --.
# Example: wait_and_pick_gpu.sh 6 -- 0 7

set -euo pipefail

WAIT_USED_MIB="${WAIT_USED_MIB:-4096}"
SLEEP_SEC="${SLEEP_SEC:-30}"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 PREFERRED_GPU [-- EXCLUDE ...]" >&2
    exit 1
fi

PREFERRED="$1"
shift
EXCLUDE=()
if [[ "${1:-}" == "--" ]]; then
    shift
    EXCLUDE=("$@")
fi

hold_gpu_active() {
    local pidfile="${HOLD_GPU_PIDFILE:-}"
    if [[ -z "${pidfile}" || ! -f "${pidfile}" ]]; then
        return 1
    fi
    local pid
    pid="$(tr -d '[:space:]' < "${pidfile}")"
    [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

is_excluded() {
    local idx="$1"
    local e
    for e in "${EXCLUDE[@]+"${EXCLUDE[@]}"}"; do
        if [[ "${idx}" == "${e}" ]]; then
            return 0
        fi
    done
    if hold_gpu_active && [[ "${idx}" == "${HOLD_GPU_ID:-}" ]]; then
        return 0
    fi
    return 1
}

while true; do
    best=""
    best_used=999999
    pref_used=""
    while IFS=',' read -r idx used; do
        idx="${idx// /}"
        used="${used// /}"
        used="${used%.*}"
        if is_excluded "${idx}"; then
            continue
        fi
        if [[ "${idx}" == "${PREFERRED}" ]]; then
            pref_used="${used}"
        fi
        if [[ "${used}" -le "${WAIT_USED_MIB}" && "${used}" -lt "${best_used}" ]]; then
            best="${idx}"
            best_used="${used}"
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

    if [[ -n "${best}" ]]; then
        if [[ -n "${pref_used}" ]] && [[ "${pref_used}" -le "${WAIT_USED_MIB}" ]] && ! is_excluded "${PREFERRED}"; then
            echo "${PREFERRED}"
        else
            echo "${best}"
        fi
        exit 0
    fi
    echo "[$(date +%F\ %T)] waiting for GPU used<=${WAIT_USED_MIB} MiB (prefer ${PREFERRED}, exclude ${EXCLUDE[*]-})" >&2
    sleep "${SLEEP_SEC}"
done
