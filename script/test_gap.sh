#!/usr/bin/env bash
#SBATCH -A MST114566
#SBATCH -J SDAR_eval_hf
#SBATCH -p 8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=20:00:00
#SBATCH -o logs/eval_%j.out
#SBATCH -e logs/eval_%j.err

set -euo pipefail

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  # Slurm runs a copied script from /var/spool, so BASH_SOURCE no longer
  # points into the repository. Submission is intentionally from repo root.
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(dirname -- "${SCRIPT_DIR}")"
fi

if [[ ! -f "${REPO_ROOT}/script/eval_launcher.py" ]]; then
  echo "Submit from the repository root: sbatch script/test_gap.sh ROUTE" >&2
  exit 2
fi

cd "${REPO_ROOT}"
source "${REPO_ROOT}/.venv-sdar/bin/activate"
exec python "${REPO_ROOT}/script/eval_launcher.py" "$@"
