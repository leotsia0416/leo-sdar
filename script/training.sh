#!/usr/bin/env bash
#SBATCH -A MST114566
#SBATCH -J SDAR_train
#SBATCH -p 16gpus
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=48:00:00
#SBATCH -o logs/train_%j.out
#SBATCH -e logs/train_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

if [[ -n "${SDAR_REPO_ROOT:-}" ]]; then
  REPO_ROOT="${SDAR_REPO_ROOT}"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
  JOB_RECORD="$(scontrol show job -o "${SLURM_JOB_ID}")"
  if [[ ! "${JOB_RECORD}" =~ (^|[[:space:]])Command=([^[:space:]]+) ]]; then
    echo "Cannot resolve the submitted script from Slurm job ${SLURM_JOB_ID}." >&2
    exit 2
  fi
  JOB_SCRIPT="${BASH_REMATCH[2]}"
  [[ "${JOB_SCRIPT}" == /* ]] || JOB_SCRIPT="${SLURM_SUBMIT_DIR:-$PWD}/${JOB_SCRIPT}"
  REPO_ROOT="$(cd -- "$(dirname -- "${JOB_SCRIPT}")/.." && pwd -P)"
else
  REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
fi

if [[ ! -f "${REPO_ROOT}/script/train_launcher.py" ]]; then
  echo "Invalid SDAR repository: ${REPO_ROOT}" >&2
  exit 2
fi
ENV_PYTHON="${REPO_ROOT}/.venv-sdar/bin/python"
if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Missing ${ENV_PYTHON}; run: cd ${REPO_ROOT} && python3 setup.py" >&2
  exit 2
fi

cd "${REPO_ROOT}"
exec "${ENV_PYTHON}" "${REPO_ROOT}/script/train_launcher.py" "$@"
