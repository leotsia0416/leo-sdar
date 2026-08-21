#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_remask
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=20:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_remask_full_paired_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_remask_full_paired_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-local}"
MODEL_PATH="${SDAR_RANDOM_FULL_MODEL_PATH:-${SDAR_MODEL_PATH:-${REPO_ROOT}/training/model/SDAR-1.7B-Chat}}"
REMASK_LABEL="${SDAR_REMASK_METHOD_LABEL:-random}"
REMASK_POLICY="${SDAR_REMASK_METHOD_POLICY:-random}"
REMASK_THRESHOLD="${SDAR_REMASK_METHOD_THRESHOLD:-0.5}"
WORK_ROOT="${SDAR_RANDOM_FULL_WORK_ROOT:-${REPO_ROOT}/evaluation/opencompass/outputs/eval-${REMASK_LABEL}-remask-full-${RUN_STAMP}_job${JOB_TAG}}"

echo "Full paired eval model: ${MODEL_PATH}" >&2
echo "Full paired eval method: ${REMASK_LABEL} (policy=${REMASK_POLICY}, threshold=${REMASK_THRESHOLD})" >&2
echo "Full paired eval output: ${WORK_ROOT}" >&2

run_case() {
  local label="$1"
  local policy="$2"
  local threshold="$3"
  local work_dir="${WORK_ROOT%/}/${label}"

  cd "${REPO_ROOT}"
  export SDAR_MODEL_PATH="${MODEL_PATH}"
  export SDAR_FULL_DATASET=true
  export SDAR_EVAL_SCOPE="gsm8k"
  export SDAR_USE_REMASK="true"
  export SDAR_EVAL_CONFIG="configs/eval_sdar_gap_hf.py"
  export SDAR_REMASK_POLICY="${policy}"
  export SDAR_REMASK_THRESHOLD="${threshold}"
  export SDAR_REMASK_SCORE_BACKEND="confidence"
  export SDAR_MAX_REMASK_CANDIDATES="${SDAR_RANDOM_FULL_MAX_REMASK_CANDIDATES:-1}"
  export SDAR_REMASK_BUDGET_RATIO="${SDAR_RANDOM_FULL_REMASK_BUDGET_RATIO:-0.0}"
  export SDAR_REMASK_START_TOKENS="${SDAR_RANDOM_FULL_REMASK_START_TOKENS:-64}"
  export SDAR_REMASK_PREFIX_GUARD_TOKENS="${SDAR_RANDOM_FULL_REMASK_PREFIX_GUARD_TOKENS:-64}"
  export SDAR_REMASK_TAIL_GUARD_BLOCKS="${SDAR_RANDOM_FULL_REMASK_TAIL_GUARD_BLOCKS:-0}"
  export SDAR_WORK_DIR="${work_dir}"
  export SDAR_RECORD_REMASK=true

  echo "[${label}] policy=${policy} threshold=${threshold} work_dir=${work_dir}" >&2
  bash "${REPO_ROOT}/script/test_gap.sh"
}

run_case "baseline" "none" "1.0"
run_case "${REMASK_LABEL}" "${REMASK_POLICY}" "${REMASK_THRESHOLD}"

BASE_RESULTS="$(find "${WORK_ROOT}/baseline" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"
REMASK_RESULTS="$(find "${WORK_ROOT}/${REMASK_LABEL}" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"
REMASK_TRACE="$(find "${WORK_ROOT}/${REMASK_LABEL}" -path '*/summary/remask_trace.jsonl' -type f | sort | tail -n 1)"

python "${REPO_ROOT}/script/helpers/summarize_paired_remask_eval.py" \
  --baseline-results "${BASE_RESULTS}" \
  --remask-results "${REMASK_RESULTS}" \
  --remask-trace "${REMASK_TRACE}" \
  --method-name "${REMASK_LABEL}" \
  --output-text "${WORK_ROOT}/${REMASK_LABEL}_paired_summary.txt" \
  --output-json "${WORK_ROOT}/${REMASK_LABEL}_paired_summary.json"
