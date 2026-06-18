#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${SDAR_REPO_ROOT:-/work/leotsia0416/projects/SDAR}"
RUNNER="${REPO_ROOT}/script/experiments/run_lmdeploy_gap_regenerate_gsm8k_uv.sh"
JOB_TAG="${SLURM_JOB_ID:-local}"
TEST_RANGE="${SDAR_TEST_RANGE:-[128:192]}"
PAIR_ROOT="${SDAR_PAIRED_WORK_ROOT:-${REPO_ROOT}/outputs/eval-lmdeploy-gap-regenerate-paired/job${JOB_TAG}}"

run_case() {
  local label="$1"
  local max_rollbacks="$2"
  local max_rollback_tokens="$3"

  SDAR_TEST_RANGE="${TEST_RANGE}" \
  SDAR_INFER_BATCH_SIZE="${SDAR_INFER_BATCH_SIZE:-1}" \
  SDAR_MAX_NEW_TOKENS="${SDAR_MAX_NEW_TOKENS:-512}" \
  SDAR_GAP_REGENERATE_MAX_TOTAL_ROLLBACKS="${max_rollbacks}" \
  SDAR_GAP_REGENERATE_MAX_TOTAL_TOKENS="${max_rollback_tokens}" \
  SDAR_WORK_DIR="${PAIR_ROOT}/${label}" \
  bash "${RUNNER}"
}

run_case "no_remask" 0 0
run_case "hf_parity_remask" "${SDAR_PAIRED_MAX_ROLLBACKS:-16}" "${SDAR_PAIRED_MAX_ROLLBACK_TOKENS:-192}"

BASE_RESULT="$(find "${PAIR_ROOT}/no_remask" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"
REMASK_RESULT="$(find "${PAIR_ROOT}/hf_parity_remask" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"

"${REPO_ROOT}/.venv/bin/python" - "${BASE_RESULT}" "${REMASK_RESULT}" "${PAIR_ROOT}/paired_summary.json" <<'PY'
import json
import sys
from pathlib import Path

base_path, remask_path, output_path = map(Path, sys.argv[1:])
base = json.loads(base_path.read_text())["details"]
remask = json.loads(remask_path.read_text())["details"]

base_correct = [bool(row["correct"][0]) for row in base]
remask_correct = [bool(row["correct"][0]) for row in remask]
summary = {
    "num_examples": len(base_correct),
    "no_remask_correct": sum(base_correct),
    "no_remask_accuracy": 100.0 * sum(base_correct) / len(base_correct),
    "remask_correct": sum(remask_correct),
    "remask_accuracy": 100.0 * sum(remask_correct) / len(remask_correct),
    "wrong_to_right": sum(not before and after for before, after in zip(base_correct, remask_correct)),
    "right_to_wrong": sum(before and not after for before, after in zip(base_correct, remask_correct)),
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
