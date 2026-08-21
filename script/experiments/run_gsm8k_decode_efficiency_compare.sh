#!/bin/bash
set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
WORK_ROOT="${SDAR_EFF_WORK_ROOT:-${REPO_ROOT}/outputs/gsm8k_decode_efficiency_${RUN_STAMP}}"
TEST_RANGE="${SDAR_EFF_TEST_RANGE:-}"
FULL_DATASET="${SDAR_EFF_FULL_DATASET:-true}"
MAX_NEW_TOKENS="${SDAR_EFF_MAX_NEW_TOKENS:-1536}"
INFER_BATCH_SIZE="${SDAR_EFF_INFER_BATCH_SIZE:-1}"

NATIVE_MODEL_PATH="${SDAR_NATIVE_MODEL_PATH:-}"
SFT_MODEL_PATH="${SDAR_SFT_MODEL_PATH:-}"
DRPO_MODEL_PATH="${SDAR_DRPO_MODEL_PATH:-}"

mkdir -p "${WORK_ROOT}"

run_case() {
  local label="$1"
  local model_path="$2"
  local use_remask="$3"
  local case_root="${WORK_ROOT}/${label}"

  if [[ -z "${model_path}" ]]; then
    echo "Skip ${label}: model path is empty" >&2
    return 0
  fi

  mkdir -p "${case_root}"
  export SDAR_MODEL_PATH="${model_path}"
  export SDAR_MODEL_NAME="${label}"
  export SDAR_EVAL_SCOPE="gsm8k"
  export SDAR_EVAL_CONFIG="configs/eval_sdar_gap_hf.py"
  export SDAR_EVAL_GPUS="1"
  export SDAR_INFER_BATCH_SIZE="${INFER_BATCH_SIZE}"
  export SDAR_FULL_DATASET="${FULL_DATASET}"
  export SDAR_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
  export SDAR_WORK_DIR="${case_root}"
  export SDAR_RECORD_REMASK="true"
  export SDAR_RECORD_REMASK_EVENTS="true"

  if [[ -n "${TEST_RANGE}" ]]; then
    export SDAR_TEST_RANGE="${TEST_RANGE}"
  else
    unset SDAR_TEST_RANGE
  fi

  if [[ "${use_remask}" == "true" ]]; then
    export SDAR_USE_REMASK="true"
    export SDAR_REMASK_START_RATIO="${SDAR_EFF_REMASK_START_RATIO:-0.0}"
    export SDAR_REMASK_START_TOKENS="${SDAR_EFF_REMASK_START_TOKENS:-128}"
    export SDAR_REMASK_PREFIX_GUARD_TOKENS="${SDAR_EFF_REMASK_PREFIX_GUARD_TOKENS:-128}"
    export SDAR_REMASK_TAIL_GUARD_BLOCKS="${SDAR_EFF_REMASK_TAIL_GUARD_BLOCKS:-1}"
    export SDAR_REMASK_INTERVAL_BLOCKS="${SDAR_EFF_REMASK_INTERVAL_BLOCKS:-2}"
    export SDAR_REMASK_WINDOW_BLOCKS="${SDAR_EFF_REMASK_WINDOW_BLOCKS:-3}"
    export SDAR_REMASK_THRESHOLD="${SDAR_EFF_REMASK_THRESHOLD:-0.85}"
    export SDAR_CONFIDENCE_THRESHOLD="${SDAR_EFF_CONFIDENCE_THRESHOLD:-0.95}"
  else
    export SDAR_USE_REMASK="false"
    unset SDAR_REMASK_START_RATIO
    unset SDAR_REMASK_START_TOKENS
    unset SDAR_REMASK_PREFIX_GUARD_TOKENS
    unset SDAR_REMASK_TAIL_GUARD_BLOCKS
    unset SDAR_REMASK_INTERVAL_BLOCKS
    unset SDAR_REMASK_WINDOW_BLOCKS
    unset SDAR_REMASK_THRESHOLD
    unset SDAR_CONFIDENCE_THRESHOLD
  fi

  echo "[${label}] model=${model_path} use_remask=${use_remask}" >&2
  bash "${REPO_ROOT}/script/test_gap.sh"
}

run_case "native_sdar" "${NATIVE_MODEL_PATH}" "false"
run_case "sft" "${SFT_MODEL_PATH}" "false"
run_case "drpo" "${DRPO_MODEL_PATH}" "true"

python - "${WORK_ROOT}" <<'PY'
import sys
from pathlib import Path

work_root = Path(sys.argv[1])

def read_metric(path: Path, key: str):
    prefix = f"{key}="
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line.split("=", 1)[1]
    return "NA"

print("label\tnum_examples\ttotal_wall_time_sec\toverall_tokens_per_sec\toverall_tokens_per_forward\tavg_forward_calls_per_example\tavg_final_output_tokens_per_example\tavg_remasked_tokens_per_example\trecompute_ratio_vs_final_output")
for case_dir in sorted(p for p in work_root.iterdir() if p.is_dir()):
    summary_candidates = list(case_dir.glob("**/summary/decode_efficiency_summary.txt"))
    if not summary_candidates:
      continue
    summary_path = summary_candidates[0]
    print(
        "\t".join([
            case_dir.name,
            read_metric(summary_path, "num_examples"),
            read_metric(summary_path, "total_wall_time_sec"),
            read_metric(summary_path, "overall_tokens_per_sec"),
            read_metric(summary_path, "overall_tokens_per_forward"),
            read_metric(summary_path, "avg_forward_calls_per_example"),
            read_metric(summary_path, "avg_final_output_tokens_per_example"),
            read_metric(summary_path, "avg_remasked_tokens_per_example"),
            read_metric(summary_path, "recompute_ratio_vs_final_output"),
        ])
    )
PY
