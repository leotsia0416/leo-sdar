#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_gsmbud
#SBATCH -p 8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=20:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_gsm8k_budget_sweep_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_gsm8k_budget_sweep_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

CHECKPOINT_PATH="${SDAR_GSM8K_BUDGET_MODEL_PATH:-${REPO_ROOT}/checkpoint/grpo_from_remask_head_ref_only_90861/checkpoint-450}"
BUDGETS="${SDAR_GSM8K_BUDGET_STEPS:-0 4 8 16 32 64}"
WORK_ROOT="${SDAR_GSM8K_BUDGET_WORK_ROOT:-./outputs/hf_gsm8k_ckpt450_rt0505_budget_sweep_start64_bs16_8gpu_${RUN_STAMP}}"
REMASK_THRESHOLD="${SDAR_GSM8K_BUDGET_REMASK_THRESHOLD:-0.505}"
CONFIDENCE_THRESHOLD="${SDAR_GSM8K_BUDGET_CONFIDENCE_THRESHOLD:-0.95}"
REMASK_START_RATIO="${SDAR_GSM8K_BUDGET_REMASK_START_RATIO:-0.0}"
REMASK_START_TOKENS="${SDAR_GSM8K_BUDGET_REMASK_START_TOKENS:-64}"
REMASK_PREFIX_GUARD_TOKENS="${SDAR_GSM8K_BUDGET_REMASK_PREFIX_GUARD_TOKENS:-64}"
REMASK_TAIL_GUARD_BLOCKS="${SDAR_GSM8K_BUDGET_REMASK_TAIL_GUARD_BLOCKS:-1}"
REMASK_INTERVAL_BLOCKS="${SDAR_GSM8K_BUDGET_REMASK_INTERVAL_BLOCKS:-2}"
REMASK_WINDOW_BLOCKS="${SDAR_GSM8K_BUDGET_REMASK_WINDOW_BLOCKS:-3}"
MAX_NEW_TOKENS="${SDAR_GSM8K_BUDGET_MAX_NEW_TOKENS:-1536}"
EVAL_GPUS="${SDAR_GSM8K_BUDGET_EVAL_GPUS:-8}"
INFER_BATCH_SIZE="${SDAR_GSM8K_BUDGET_INFER_BATCH_SIZE:-16}"
FULL_DATASET_SIZE="${SDAR_GSM8K_BUDGET_FULL_DATASET_SIZE:-1319}"

if [[ ! -d "${CHECKPOINT_PATH}" ]]; then
  echo "Missing checkpoint path: ${CHECKPOINT_PATH}" >&2
  exit 1
fi

case "${WORK_ROOT}" in
  /*) WORK_ROOT_ABS="${WORK_ROOT}" ;;
  *) WORK_ROOT_ABS="${REPO_ROOT}/${WORK_ROOT#./}" ;;
esac
mkdir -p "${WORK_ROOT_ABS}"
SUMMARY_TSV="${WORK_ROOT_ABS}/summary.tsv"

python - <<'PY' > "${SUMMARY_TSV}"
columns = [
    'label',
    'subset_size',
    'accuracy',
    'event_checks',
    'active_checks',
    'active_candidate_checks',
    'triggered_checks',
    'trigger_rate_active_candidates',
    'best_score_p10',
    'best_score_p25',
    'best_score_p50',
    'best_score_p75',
    'best_score_p90',
    'best_score_p95',
    'best_score_min',
    'best_score_max',
    'triggered_best_score_p50',
    'triggered_best_score_p90',
    'score_margin_p50',
    'score_margin_p90',
    'would_trigger_rate_at_0.30',
    'would_trigger_rate_at_0.40',
    'would_trigger_rate_at_0.50',
    'would_trigger_rate_at_0.60',
    'would_trigger_rate_at_0.70',
    'would_trigger_rate_at_0.80',
    'would_trigger_rate_at_0.90',
]
print('\t'.join(columns))
PY

echo "checkpoint_path=${CHECKPOINT_PATH}" >&2
echo "work_root=${WORK_ROOT_ABS}" >&2
echo "budgets=${BUDGETS}" >&2
echo "remask_threshold=${REMASK_THRESHOLD}" >&2
echo "remask_start_tokens=${REMASK_START_TOKENS}" >&2
echo "remask_prefix_guard_tokens=${REMASK_PREFIX_GUARD_TOKENS}" >&2
echo "remask_interval_blocks=${REMASK_INTERVAL_BLOCKS}" >&2
echo "remask_window_blocks=${REMASK_WINDOW_BLOCKS}" >&2
echo "eval_gpus=${EVAL_GPUS}" >&2
echo "infer_batch_size=${INFER_BATCH_SIZE}" >&2

cd "${REPO_ROOT}"

for budget in ${BUDGETS}; do
  label="rstep${budget}"
  case_root="${WORK_ROOT_ABS}/${label}"
  trace_path="${case_root}/remask_trace.jsonl"
  event_trace_path="${case_root}/remask_event_trace.jsonl"
  remask_summary_path="${case_root}/remask_summary.txt"
  event_summary_path="${case_root}/event_summary.txt"
  score_summary_path="${case_root}/score_summary.txt"

  mkdir -p "${case_root}"
  rm -f "${trace_path}" "${event_trace_path}" "${remask_summary_path}" "${event_summary_path}" "${score_summary_path}"

  echo "[${label}] max_remask_steps_per_example=${budget}" >&2
  echo "[${label}] case_root=${case_root}" >&2

  export SDAR_MODEL_PATH="${CHECKPOINT_PATH}"
  export SDAR_MODEL_NAME="$(basename "${CHECKPOINT_PATH}")"
  export SDAR_EVAL_SCOPE="gsm8k"
  export SDAR_EVAL_CONFIG="configs/eval_sdar_gap_hf.py"
  export SDAR_USE_REMASK="true"
  export SDAR_EVAL_GPUS="${EVAL_GPUS}"
  export SDAR_INFER_BATCH_SIZE="${INFER_BATCH_SIZE}"
  export SDAR_FULL_DATASET="true"
  unset SDAR_TEST_RANGE
  export SDAR_CONFIDENCE_THRESHOLD="${CONFIDENCE_THRESHOLD}"
  export SDAR_REMASK_THRESHOLD="${REMASK_THRESHOLD}"
  export SDAR_MAX_REMASK_STEPS_PER_EXAMPLE="${budget}"
  export SDAR_REMASK_START_RATIO="${REMASK_START_RATIO}"
  export SDAR_REMASK_START_TOKENS="${REMASK_START_TOKENS}"
  export SDAR_REMASK_PREFIX_GUARD_TOKENS="${REMASK_PREFIX_GUARD_TOKENS}"
  export SDAR_REMASK_TAIL_GUARD_BLOCKS="${REMASK_TAIL_GUARD_BLOCKS}"
  export SDAR_REMASK_INTERVAL_BLOCKS="${REMASK_INTERVAL_BLOCKS}"
  export SDAR_REMASK_WINDOW_BLOCKS="${REMASK_WINDOW_BLOCKS}"
  export SDAR_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
  export SDAR_RECORD_REMASK="true"
  export SDAR_RECORD_REMASK_EVENTS="true"
  export SDAR_WORK_DIR="${case_root}"
  export SDAR_REMASK_TRACE_PATH="${trace_path}"
  export SDAR_REMASK_EVENT_TRACE_PATH="${event_trace_path}"
  export SDAR_REMASK_SUMMARY_PATH="${remask_summary_path}"

  bash "${REPO_ROOT}/script/test_gap.sh"

  result_path="$(find "${case_root}" -type f -path '*/results/*/gsm8k.json' | sort | tail -n 1)"
  if [[ -z "${result_path}" ]]; then
    echo "[${label}] Missing gsm8k result json under ${case_root}" >&2
    exit 1
  fi

  python "${REPO_ROOT}/script/helpers/analyze_remask_event_trace.py" "${event_trace_path}" > "${event_summary_path}"
  python "${REPO_ROOT}/script/helpers/summarize_gsm8k_remask_score_probe.py" \
    --label "${label}" \
    --subset-size "${FULL_DATASET_SIZE}" \
    --event-trace "${event_trace_path}" \
    --results "${result_path}" > "${score_summary_path}"
  python "${REPO_ROOT}/script/helpers/summarize_gsm8k_remask_score_probe.py" \
    --label "${label}" \
    --subset-size "${FULL_DATASET_SIZE}" \
    --event-trace "${event_trace_path}" \
    --results "${result_path}" \
    --tsv | tail -n 1 >> "${SUMMARY_TSV}"
done

echo "Completed full GSM8K remask budget sweep. Summary written to ${SUMMARY_TSV}" >&2
cat "${SUMMARY_TSV}" >&2
