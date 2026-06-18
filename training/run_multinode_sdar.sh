#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LLAMAFACTORY_ROOT="$PROJECT_ROOT/training/llama_factory_sdar"
VENV_PYTHON="${VENV_PYTHON:-$PROJECT_ROOT/.venv/bin/python}"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Python env not found: $VENV_PYTHON" >&2
  echo "Expected uv environment at $PROJECT_ROOT/.venv" >&2
  exit 1
fi

if [[ ! -d "$LLAMAFACTORY_ROOT" ]]; then
  echo "LlamaFactory directory not found: $LLAMAFACTORY_ROOT" >&2
  exit 1
fi

DEFAULT_CONFIG="$LLAMAFACTORY_ROOT/examples/train_full_sdar/sdar_4b/sdar_8b_math_cot_full.yaml"
CONFIG_PATH="${CONFIG_PATH:-$DEFAULT_CONFIG}"

NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

export FORCE_TORCHRUN=1
export NNODES
export NODE_RANK
export NPROC_PER_NODE
export MASTER_ADDR
export MASTER_PORT

export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$PROJECT_ROOT/.cache/modelscope}"
export TORCH_CUDA_CACHE_PATH="${TORCH_CUDA_CACHE_PATH:-$PROJECT_ROOT/.cache/torch}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONPATH="$LLAMAFACTORY_ROOT:${PYTHONPATH:-}"

mkdir -p "$HF_HOME" "$MODELSCOPE_CACHE" "$TORCH_CUDA_CACHE_PATH"

cd "$LLAMAFACTORY_ROOT"

echo "Launching SDAR training"
echo "  config: $CONFIG_PATH"
echo "  nnodes: $NNODES"
echo "  node_rank: $NODE_RANK"
echo "  nproc_per_node: $NPROC_PER_NODE"
echo "  master: $MASTER_ADDR:$MASTER_PORT"

"$VENV_PYTHON" -m llamafactory.cli train "$CONFIG_PATH"
