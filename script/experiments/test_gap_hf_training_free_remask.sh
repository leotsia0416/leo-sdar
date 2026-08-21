#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_tfree
#SBATCH -p normal,normal2
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --time=20:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_training_free_remask_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_training_free_remask_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
CHECKPOINT_PATH="${SDAR_TF_MODEL_PATH:-${SDAR_MODEL_PATH:-${REPO_ROOT}/Models/SDAR-1.7B-Chat}}"
WORK_ROOT="${SDAR_TF_WORK_ROOT:-./outputs/eval-chat-sdar-gap-training-free-remask}"
REMASK_THRESHOLD="${SDAR_TF_REMASK_THRESHOLD:-${SDAR_REMASK_THRESHOLD:-0.5}}"
REMASK_START_RATIO="${SDAR_TF_REMASK_START_RATIO:-${SDAR_REMASK_START_RATIO:-0.0}}"
REMASK_INTERVAL_BLOCKS="${SDAR_TF_REMASK_INTERVAL_BLOCKS:-${SDAR_REMASK_INTERVAL_BLOCKS:-1}}"
REMASK_WINDOW_BLOCKS="${SDAR_TF_REMASK_WINDOW_BLOCKS:-${SDAR_REMASK_WINDOW_BLOCKS:-5}}"
MAX_REMASK_CANDIDATES="${SDAR_TF_MAX_REMASK_CANDIDATES:-${SDAR_MAX_REMASK_CANDIDATES:-1}}"
BUDGET_RATIO="${SDAR_TF_REMASK_BUDGET_RATIO:-${SDAR_REMASK_BUDGET_RATIO:-0.0}}"

run_case() {
  local label="$1"
  local policy="$2"
  local threshold="$3"
  local work_dir="${WORK_ROOT%/}/${label}"

  echo "[${label}] model=${CHECKPOINT_PATH}" >&2
  echo "[${label}] remask_policy=${policy}" >&2
  echo "[${label}] remask_threshold=${threshold}" >&2
  echo "[${label}] max_remask_candidates=${MAX_REMASK_CANDIDATES}" >&2
  echo "[${label}] remask_budget_ratio=${BUDGET_RATIO}" >&2
  echo "[${label}] work_dir=${work_dir}" >&2

  cd "${REPO_ROOT}"
  export SDAR_MODEL_PATH="${CHECKPOINT_PATH}"
  export SDAR_EVAL_SCOPE="${SDAR_TF_EVAL_SCOPE:-${SDAR_EVAL_SCOPE:-gsm8k}}"
  export SDAR_USE_REMASK="true"
  export SDAR_EVAL_CONFIG="${SDAR_TF_EVAL_CONFIG:-${SDAR_EVAL_CONFIG:-configs/eval_sdar_gap_hf.py}}"
  export SDAR_REMASK_POLICY="${policy}"
  export SDAR_REMASK_SCORE_BACKEND="confidence"
  export SDAR_REMASK_THRESHOLD="${threshold}"
  export SDAR_REMASK_BUDGET_RATIO="${BUDGET_RATIO}"
  export SDAR_MAX_REMASK_CANDIDATES="${MAX_REMASK_CANDIDATES}"
  export SDAR_REMASK_START_RATIO="${REMASK_START_RATIO}"
  export SDAR_REMASK_INTERVAL_BLOCKS="${REMASK_INTERVAL_BLOCKS}"
  export SDAR_REMASK_WINDOW_BLOCKS="${REMASK_WINDOW_BLOCKS}"
  export SDAR_WORK_DIR="${work_dir}"
  bash "${REPO_ROOT}/script/test_gap.sh"
}

run_case "sdar" "none" "1.0"
run_case "uniform" "uniform" "${REMASK_THRESHOLD}"
run_case "low_confidence" "low_confidence" "${REMASK_THRESHOLD}"
run_case "margin" "margin" "${REMASK_THRESHOLD}"
run_case "budget_confidence" "budget_confidence" "${REMASK_THRESHOLD}"
