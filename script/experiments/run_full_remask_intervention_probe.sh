#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_fullremask
#SBATCH -p normal,normal2
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/full_remask_intervention_probe_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/full_remask_intervention_probe_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
DEFAULT_TRAIN_ENV_PREFIX="/home/leotsia0416/.conda/envs/sdar"
TRAIN_ENV_PREFIX="${TRAIN_ENV_PREFIX:-${DEFAULT_TRAIN_ENV_PREFIX}}"
VENDOR_PYTHONPATH="${VENDOR_PYTHONPATH:-${REPO_ROOT}/vendor}"
TRAIN_HF_HOME="${TRAIN_HF_HOME:-${REPO_ROOT}/Models/hf}"
HF_HOME="${TRAIN_HF_HOME}"
HF_MODULES_CACHE="${HF_HOME}/modules"
export HF_HOME HF_MODULES_CACHE
unset TRANSFORMERS_CACHE

resolve_latest_training_root() {
  if [[ ! -d "${REPO_ROOT}/checkpoint" ]]; then
    return 0
  fi
  find "${REPO_ROOT}/checkpoint" -mindepth 1 -maxdepth 1 -type d -name 'training_*' | sort -V | tail -n 1
}

resolve_latest_checkpoint_dir() {
  local checkpoint_root="${1:-}"
  if [[ -z "${checkpoint_root}" || ! -d "${checkpoint_root}" ]]; then
    return 0
  fi
  find "${checkpoint_root}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1
}

DEFAULT_CHECKPOINT_PATH="$(resolve_latest_checkpoint_dir "$(resolve_latest_training_root)")"
if [[ -z "${DEFAULT_CHECKPOINT_PATH}" ]]; then
  DEFAULT_CHECKPOINT_PATH="${REPO_ROOT}/Models/SDAR-1.7B-Chat-"
fi

RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_PATH="${SDAR_FULL_REMASK_PROBE_MODEL_PATH:-${DEFAULT_CHECKPOINT_PATH}}"
DATA_PATH="${SDAR_FULL_REMASK_PROBE_DATA:-${REPO_ROOT}/training/llama_factory_sdar/data/math_train_hard_boxed_prompt_local.jsonl}"
OUTPUT_DIR="${SDAR_FULL_REMASK_PROBE_OUTPUT_DIR:-${REPO_ROOT}/outputs/full_remask_intervention_probe_${RUN_STAMP}}"
NUM_EXAMPLES="${SDAR_FULL_REMASK_PROBE_NUM_EXAMPLES:-8}"
START_INDEX="${SDAR_FULL_REMASK_PROBE_START_INDEX:-0}"
MAX_BLOCKS="${SDAR_FULL_REMASK_PROBE_MAX_BLOCKS:-50}"
BRANCH_BATCH_SIZE="${SDAR_FULL_REMASK_PROBE_BRANCH_BATCH_SIZE:-8}"
MAX_SEQ_LEN="${SDAR_FULL_REMASK_PROBE_MAX_SEQ_LEN:-2048}"
ROLLOUT_STEPS="${SDAR_FULL_REMASK_PROBE_ROLLOUT_STEPS:-3}"
TEMPERATURE="${SDAR_FULL_REMASK_PROBE_TEMPERATURE:-0.0}"
TOP_K="${SDAR_FULL_REMASK_PROBE_TOP_K:-0}"
TOP_P="${SDAR_FULL_REMASK_PROBE_TOP_P:-1.0}"
INCLUDE_TEXT="${SDAR_FULL_REMASK_PROBE_INCLUDE_TEXT:-false}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Missing model path: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -f "${DATA_PATH}" ]]; then
  echo "Missing data path: ${DATA_PATH}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
if [[ -d "${VENDOR_PYTHONPATH}" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${VENDOR_PYTHONPATH}"
fi
export CUDA_HOME="${CUDA_HOME:-/work/HPC_software/LMOD/nvidia/packages/cuda-12.6}"
if [[ -x "${CUDA_HOME}/bin/nvcc" ]]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi
export PATH="${TRAIN_ENV_PREFIX}/bin:${PATH}"
PYTHON_BIN="${PYTHON_BIN:-${TRAIN_ENV_PREFIX}/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Missing python executable: ${PYTHON_BIN}" >&2
  exit 1
fi

echo "model=${MODEL_PATH}" >&2
echo "data=${DATA_PATH}" >&2
echo "output_dir=${OUTPUT_DIR}" >&2
echo "num_examples=${NUM_EXAMPLES}" >&2
echo "start_index=${START_INDEX}" >&2
echo "max_blocks=${MAX_BLOCKS}" >&2
echo "python=${PYTHON_BIN}" >&2

include_text_args=()
if [[ "${INCLUDE_TEXT}" == "true" ]]; then
  include_text_args=(--include-text)
fi

"${PYTHON_BIN}" "${REPO_ROOT}/script/analysis/run_full_remask_intervention_probe.py" \
  --model "${MODEL_PATH}" \
  --data "${DATA_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --num-examples "${NUM_EXAMPLES}" \
  --start-index "${START_INDEX}" \
  --max-seq-len "${MAX_SEQ_LEN}" \
  --max-blocks "${MAX_BLOCKS}" \
  --branch-batch-size "${BRANCH_BATCH_SIZE}" \
  --rollout-steps "${ROLLOUT_STEPS}" \
  --temperature "${TEMPERATURE}" \
  --top-k "${TOP_K}" \
  --top-p "${TOP_P}" \
  "${include_text_args[@]}"
