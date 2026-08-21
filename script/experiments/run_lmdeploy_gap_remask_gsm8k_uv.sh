#!/usr/bin/env bash
# Run SDAR LMDeploy native GAP remask evaluation on GSM8K with the uv venv.

set -euo pipefail

REPO_ROOT="${SDAR_REPO_ROOT:-/work/leotsia0416/projects/SDAR}"
EVAL_VENV="${SDAR_EVAL_VENV:-${REPO_ROOT}/.venv-lmdeploy}"
PYTHON="${EVAL_VENV}/bin/python"
OPENCOMPASS_DIR="${REPO_ROOT}/evaluation/opencompass"
CONFIG="${SDAR_EVAL_CONFIG:-configs/eval_sdar_lmdeploy_gap_remask.py}"

find_default_model_path() {
  local index_path
  local preferred=()
  local fallback=()
  while IFS= read -r index_path; do
    if grep -q '"gap_remask_head\.' "${index_path}"; then
      local model_dir
      model_dir="$(dirname "${index_path}")"
      fallback+=("${model_dir}")
      if [[ "${model_dir}" == *remask_head* && "${model_dir}" != *%j* ]]; then
        preferred+=("${model_dir}")
      fi
    fi
  done < <(find "${REPO_ROOT}/checkpoint" -path '*/model.safetensors.index.json' -print 2>/dev/null)

  if (( ${#preferred[@]} > 0 )); then
    printf '%s\n' "${preferred[@]}" | sort -V | tail -n 1
    return 0
  fi
  if (( ${#fallback[@]} > 0 )); then
    printf '%s\n' "${fallback[@]}" | sort -V | tail -n 1
    return 0
  fi
  printf '%s\n' "${REPO_ROOT}/checkpoint/training_71536"
}

if [[ $# -gt 0 ]]; then
  MODEL_PATH="${1}"
elif [[ -n "${SDAR_MODEL_PATH:-}" ]]; then
  MODEL_PATH="${SDAR_MODEL_PATH}"
else
  MODEL_PATH="$(find_default_model_path)"
fi
DATASET_PATH="${SDAR_GSM8K_PATH:-${REPO_ROOT}/cache/gsm8k}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-local}"
MODEL_NAME_DEFAULT="$(basename "${MODEL_PATH}")"
OUT_ROOT="${SDAR_WORK_DIR:-${REPO_ROOT}/outputs/eval-lmdeploy-gap-remask-gsm8k/${MODEL_NAME_DEFAULT}_${RUN_STAMP}_job${JOB_TAG}}"
TRACE_PATH="${SDAR_LMDEPLOY_REMASK_TRACE_PATH:-${OUT_ROOT}/remask_trace.jsonl}"

has_model_weights() {
  local model_dir="${1:?missing model dir}"
  [[ -e "${model_dir}/model.safetensors" ]] && return 0
  [[ -e "${model_dir}/model.safetensors.index.json" ]] && return 0
  [[ -e "${model_dir}/pytorch_model.bin" ]] && return 0
  [[ -e "${model_dir}/pytorch_model.bin.index.json" ]] && return 0
  compgen -G "${model_dir}/model-*.safetensors" >/dev/null && return 0
  return 1
}

if [[ ! -x "${PYTHON}" ]]; then
  echo "Cannot find uv eval python: ${PYTHON}" >&2
  echo "Expected the lmdeploy uv env at ${EVAL_VENV}" >&2
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path does not exist: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model path is missing config.json: ${MODEL_PATH}" >&2
  exit 1
fi
if ! has_model_weights "${MODEL_PATH}"; then
  echo "Model path is missing model weights: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${DATASET_PATH}/test.jsonl" ]]; then
  echo "GSM8K dataset is missing test.jsonl: ${DATASET_PATH}" >&2
  exit 1
fi
if [[ ! -f "${OPENCOMPASS_DIR}/${CONFIG}" ]]; then
  echo "OpenCompass config does not exist: ${OPENCOMPASS_DIR}/${CONFIG}" >&2
  exit 1
fi

mkdir -p "${OUT_ROOT}" "$(dirname "${TRACE_PATH}")" "${REPO_ROOT}/checkpoint/hf"

export PATH="${EVAL_VENV}/bin:${PATH}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${OPENCOMPASS_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/checkpoint/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_BLOCKING_WAIT="${NCCL_BLOCKING_WAIT:-1}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1200}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-12}}"

export SDAR_MODEL_PATH="${MODEL_PATH}"
export SDAR_MODEL_NAME="${SDAR_MODEL_NAME:-${MODEL_NAME_DEFAULT}}"
export SDAR_GSM8K_PATH="${DATASET_PATH}"
export SDAR_ENABLE_REMASK="${SDAR_ENABLE_REMASK:-1}"
export SDAR_EVAL_SCOPE="${SDAR_EVAL_SCOPE:-gsm8k}"
export SDAR_EVAL_GPUS="${SDAR_EVAL_GPUS:-1}"
export SDAR_LMDEPLOY_TP="${SDAR_LMDEPLOY_TP:-1}"
export SDAR_INFER_BATCH_SIZE="${SDAR_INFER_BATCH_SIZE:-1}"
export SDAR_BLOCK_LENGTH="${SDAR_BLOCK_LENGTH:-4}"
export SDAR_CONFIDENCE_THRESHOLD="${SDAR_CONFIDENCE_THRESHOLD:-0.95}"
export SDAR_MAX_NEW_TOKENS="${SDAR_MAX_NEW_TOKENS:-1536}"
export SDAR_TEMPERATURE="${SDAR_TEMPERATURE:-1.0}"
export SDAR_TOP_P="${SDAR_TOP_P:-0.95}"
export SDAR_TOP_K="${SDAR_TOP_K:-50}"
export SDAR_WORK_DIR="${OUT_ROOT}"

export SDAR_REMASK_THRESHOLD="${SDAR_REMASK_THRESHOLD:-0.50}"
export SDAR_REMASK_START_TOKENS="${SDAR_REMASK_START_TOKENS:-192}"
export SDAR_MAX_REMASK_CANDIDATES="${SDAR_MAX_REMASK_CANDIDATES:-1}"
export SDAR_LMDEPLOY_REMASK_TRACE_PATH="${TRACE_PATH}"

echo "repo_root=${REPO_ROOT}" >&2
echo "python=${PYTHON}" >&2
echo "config=${CONFIG}" >&2
echo "model_path=${SDAR_MODEL_PATH}" >&2
echo "gsm8k_path=${SDAR_GSM8K_PATH}" >&2
echo "work_dir=${SDAR_WORK_DIR}" >&2
echo "remask_trace=${SDAR_LMDEPLOY_REMASK_TRACE_PATH}" >&2
echo "remask_threshold=${SDAR_REMASK_THRESHOLD}" >&2
echo "remask_start_tokens=${SDAR_REMASK_START_TOKENS}" >&2
echo "max_remask_candidates=${SDAR_MAX_REMASK_CANDIDATES}" >&2

cd "${OPENCOMPASS_DIR}"
case "${SDAR_DRY_RUN:-0}" in
  1|true|TRUE|yes|YES|on|ON)
    "${PYTHON}" - <<'PY'
from mmengine.config import Config

cfg = Config.fromfile("configs/eval_sdar_lmdeploy_gap_remask.py")
model = cfg.models[0]
print("dry_run_ok=1")
print(f"model_type={model['type'].__name__}")
print(f"model_path={model['path']}")
print(f"datasets={[dataset['abbr'] for dataset in cfg.datasets]}")
print(f"work_dir={cfg.work_dir}")
print(f"model_kwargs={model['model_kwargs']}")
PY
    exit 0
    ;;
esac

exec "${PYTHON}" run.py "${CONFIG}"
