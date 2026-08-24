#!/usr/bin/env bash
# Compatibility shim for old experiment scripts. New jobs should call
# script/training.sh directly.

set -euo pipefail

SCRIPT_DIR="${SDAR_TRAIN_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TRAIN_ENV_PREFIX="${TRAIN_ENV_PREFIX:-${REPO_ROOT}/.venv-sdar}"

if [[ ! -x "${TRAIN_ENV_PREFIX}/bin/python" ]]; then
    echo "Training Python does not exist: ${TRAIN_ENV_PREFIX}/bin/python" >&2
    exit 1
fi

if [[ "$#" -eq 0 && -n "${TRAIN_RECIPE:-}" ]]; then
    set -- "${TRAIN_RECIPE}"
fi

exec "${TRAIN_ENV_PREFIX}/bin/python" "${SCRIPT_DIR}/train_launcher.py" "$@"
