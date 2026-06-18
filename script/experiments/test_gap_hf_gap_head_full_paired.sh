#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_gaphead
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=20:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_gap_head_full_paired_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_gap_head_full_paired_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-local}"
BASELINE_MODEL_PATH="${SDAR_BASELINE_MODEL_PATH:-${REPO_ROOT}/training/model/SDAR-1.7B-Chat}"
REMASK_MODEL_PATH="${SDAR_REMASK_MODEL_PATH:-${REPO_ROOT}/checkpoint/remask_head_conf_residual_%j}"
REMASK_LABEL="${SDAR_REMASK_METHOD_LABEL:-gap_head}"
REMASK_POLICY="${SDAR_REMASK_METHOD_POLICY:-gap_head}"
REMASK_THRESHOLD="${SDAR_REMASK_METHOD_THRESHOLD:-0.5}"
WORK_ROOT="${SDAR_GAP_HEAD_WORK_ROOT:-${REPO_ROOT}/evaluation/opencompass/outputs/eval-${REMASK_LABEL}-full-${RUN_STAMP}_job${JOB_TAG}}"

echo "Gap-head paired eval baseline model: ${BASELINE_MODEL_PATH}" >&2
echo "Gap-head paired eval remask model: ${REMASK_MODEL_PATH}" >&2
echo "Gap-head paired eval method: ${REMASK_LABEL} (policy=${REMASK_POLICY}, threshold=${REMASK_THRESHOLD})" >&2
echo "Gap-head paired eval output: ${WORK_ROOT}" >&2

run_case() {
  local label="$1"
  local model_path="$2"
  local policy="$3"
  local threshold="$4"
  local backend="$5"
  local work_dir="${WORK_ROOT%/}/${label}"

  cd "${REPO_ROOT}"
  export SDAR_MODEL_PATH="${model_path}"
  export SDAR_FULL_DATASET=true
  export SDAR_EVAL_SCOPE="gsm8k"
  export SDAR_USE_REMASK="true"
  export SDAR_EVAL_CONFIG="configs/eval_sdar_gap_hf.py"
  export SDAR_REMASK_POLICY="${policy}"
  export SDAR_REMASK_THRESHOLD="${threshold}"
  export SDAR_REMASK_SCORE_BACKEND="${backend}"
  export SDAR_MAX_REMASK_CANDIDATES="${SDAR_GAP_HEAD_MAX_REMASK_CANDIDATES:-1}"
  export SDAR_REMASK_BUDGET_RATIO="${SDAR_GAP_HEAD_REMASK_BUDGET_RATIO:-0.0}"
  export SDAR_REMASK_START_TOKENS="${SDAR_GAP_HEAD_REMASK_START_TOKENS:-64}"
  export SDAR_REMASK_PREFIX_GUARD_TOKENS="${SDAR_GAP_HEAD_REMASK_PREFIX_GUARD_TOKENS:-64}"
  export SDAR_REMASK_TAIL_GUARD_BLOCKS="${SDAR_GAP_HEAD_REMASK_TAIL_GUARD_BLOCKS:-0}"
  export SDAR_WORK_DIR="${work_dir}"
  export SDAR_RECORD_REMASK=true

  echo "[${label}] model=${model_path} policy=${policy} threshold=${threshold} backend=${backend} work_dir=${work_dir}" >&2
  bash "${REPO_ROOT}/script/test_gap.sh"
}

run_case "baseline" "${BASELINE_MODEL_PATH}" "none" "1.0" "confidence"
run_case "${REMASK_LABEL}" "${REMASK_MODEL_PATH}" "${REMASK_POLICY}" "${REMASK_THRESHOLD}" "head"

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
