#!/bin/bash

set -euo pipefail

export PATH="/usr/bin:/bin:${PATH:-}"

REPO_ROOT="/work/leotsia0416/projects/SDAR"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_DIR}/auto_submit_same_state_grpo_long.log"
SUBMIT_SCRIPT="${REPO_ROOT}/script/experiments/submit_training_same_state_grpo_from_remask_head.sh"
SINFO_BIN="/usr/bin/sinfo"

mkdir -p "${LOG_DIR}"

echo "[$(date '+%F %T')] watcher started" >> "${LOG_FILE}"

while true; do
    avail="$("${SINFO_BIN}" -h -p normal -o '%a' | sort -u | tr '\n' ' ')"
    echo "[$(date '+%F %T')] normal avail: ${avail}" >> "${LOG_FILE}"

    if "${SINFO_BIN}" -h -p normal -o '%a' | grep -qv '^inact$'; then
        echo "[$(date '+%F %T')] attempting submit" >> "${LOG_FILE}"
        if bash "${SUBMIT_SCRIPT}" >> "${LOG_FILE}" 2>&1; then
            echo "[$(date '+%F %T')] submit succeeded" >> "${LOG_FILE}"
            exit 0
        fi
        echo "[$(date '+%F %T')] submit failed; retrying in 300s" >> "${LOG_FILE}"
    fi

    sleep 300
done
