#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J lmdeploy_math_trace
#SBATCH -p normal,normal2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=1-00:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/lmdeploy_math_trace_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/lmdeploy_math_trace_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
EVAL_ENV_PREFIX="${EVAL_ENV_PREFIX:-/work/leotsia0416/sdar_eval}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-local}"

export PATH="${EVAL_ENV_PREFIX}/bin:${PATH}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}/evaluation/opencompass:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${REPO_ROOT}/Models/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=1200
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"

DATA_PATH="${SDAR_MATH_TRACE_DATA:-${REPO_ROOT}/training/llama_factory_sdar/data/math_train_hard_boxed_prompt_local.jsonl}"
MODEL_PATH="${SDAR_MATH_TRACE_MODEL:-${REPO_ROOT}/Models/SDAR-1.7B-Chat-}"
OUTPUT_DIR="${SDAR_MATH_TRACE_OUTPUT:-${REPO_ROOT}/outputs/math_train_pretrained_lmdeploy_trace/${RUN_STAMP}_job${JOB_TAG}}"

mkdir -p "${OUTPUT_DIR}" "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

echo "Math trace data: ${DATA_PATH}" >&2
echo "Math trace model: ${MODEL_PATH}" >&2
echo "Math trace output: ${OUTPUT_DIR}" >&2

ARGS=(
  --data "${DATA_PATH}"
  --model-path "${MODEL_PATH}"
  --output-dir "${OUTPUT_DIR}"
  --start "${SDAR_MATH_TRACE_START:-0}"
  --batch-size "${SDAR_MATH_TRACE_BATCH_SIZE:-32}"
  --tp "${SDAR_MATH_TRACE_TP:-1}"
  --block-length "${SDAR_BLOCK_LENGTH:-4}"
  --confidence-threshold "${SDAR_CONFIDENCE_THRESHOLD:-0.95}"
  --max-new-tokens "${SDAR_MAX_NEW_TOKENS:-1536}"
  --temperature "${SDAR_TEMPERATURE:-1.0}"
  --top-p "${SDAR_TOP_P:-0.95}"
  --top-k "${SDAR_TOP_K:-50}"
  --max-prefill-token-num "${SDAR_MAX_PREFILL_TOKEN_NUM:-4096}"
  --cache-max-entry-count "${SDAR_CACHE_MAX_ENTRY_COUNT:-0.6}"
)

if [[ -n "${SDAR_MATH_TRACE_LIMIT:-}" ]]; then
  ARGS+=(--limit "${SDAR_MATH_TRACE_LIMIT}")
fi

case "${SDAR_DO_SAMPLE:-false}" in
  1|true|TRUE|yes|YES|on|ON) ARGS+=(--do-sample) ;;
esac

python "${REPO_ROOT}/script/analysis/run_lmdeploy_math_train_trace.py" "${ARGS[@]}"

python "${REPO_ROOT}/script/analysis/annotate_math_wrong_remask_points.py" \
  --wrong-outputs "${OUTPUT_DIR}/wrong_outputs.jsonl" \
  --output "${OUTPUT_DIR}/wrong_remask_annotations.jsonl" \
  --summary "${OUTPUT_DIR}/wrong_remask_annotation_summary.json" \
  --window-blocks "${SDAR_MATH_TRACE_REMASK_WINDOW_BLOCKS:-3}"
