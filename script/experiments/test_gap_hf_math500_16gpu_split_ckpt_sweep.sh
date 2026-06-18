#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_m5_16g
#SBATCH -p 16gpus
#SBATCH --nodes=2
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=1-00:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_math500_16gpu_split_ckpt_sweep_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_math500_16gpu_split_ckpt_sweep_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"

CHECKPOINT_ROOT="${SDAR_MATH500_16G_CKPT_ROOT:-${REPO_ROOT}/checkpoint/grpo_from_remask_head_ref_only_90861}"
EARLY_CKPTS="${SDAR_MATH500_16G_EARLY_CKPTS:-checkpoint-50 checkpoint-250 checkpoint-450}"
LATE_CKPTS="${SDAR_MATH500_16G_LATE_CKPTS:-checkpoint-650 checkpoint-850 checkpoint-950}"
THRESHOLDS="${SDAR_MATH500_16G_THRESHOLDS:-0.50}"
WORK_ROOT="${SDAR_MATH500_16G_WORK_ROOT:-${REPO_ROOT}/outputs/math500_grpo90861_ckpt50_250_450_650_850_950_rt050_bs16_16gpu_${RUN_STAMP}}"
EVAL_GPUS="${SDAR_MATH500_16G_EVAL_GPUS:-8}"
INFER_BATCH_SIZE="${SDAR_MATH500_16G_INFER_BATCH_SIZE:-16}"

echo "checkpoint_root=${CHECKPOINT_ROOT}" >&2
echo "early_ckpts=${EARLY_CKPTS}" >&2
echo "late_ckpts=${LATE_CKPTS}" >&2
echo "thresholds=${THRESHOLDS}" >&2
echo "work_root=${WORK_ROOT}" >&2
echo "slurm_job_nodelist=${SLURM_JOB_NODELIST:-}" >&2

if [[ ! -d "${CHECKPOINT_ROOT}" ]]; then
  echo "Missing checkpoint root: ${CHECKPOINT_ROOT}" >&2
  exit 1
fi

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
if [[ "${#NODES[@]}" -lt 2 ]]; then
  echo "Expected at least 2 nodes for 16GPU split job; got ${#NODES[@]}" >&2
  exit 1
fi

mkdir -p "${WORK_ROOT}"

run_half() {
  local node="$1"
  local split_name="$2"
  local ckpts="$3"
  local split_work_root="${WORK_ROOT}/${split_name}"

  echo "[${split_name}] node=${node}" >&2
  echo "[${split_name}] ckpts=${ckpts}" >&2
  echo "[${split_name}] work_root=${split_work_root}" >&2

  srun --exclusive --nodes=1 --ntasks=1 --cpus-per-task=56 \
    --gres=gpu:H200:8 -w "${node}" \
    env \
      SDAR_MATH500_MULTI_CKPT_ROOT="${CHECKPOINT_ROOT}" \
      SDAR_MATH500_MULTI_CKPTS="${ckpts}" \
      SDAR_MATH500_MULTI_THRESHOLDS="${THRESHOLDS}" \
      SDAR_MATH500_MULTI_WORK_ROOT="${split_work_root}" \
      SDAR_MATH500_SWEEP_EVAL_GPUS="${EVAL_GPUS}" \
      SDAR_MATH500_SWEEP_INFER_BATCH_SIZE="${INFER_BATCH_SIZE}" \
      bash "${REPO_ROOT}/script/experiments/test_gap_hf_math500_multi_ckpt_threshold_sweep.sh"
}

run_half "${NODES[0]}" "early" "${EARLY_CKPTS}" &
pid_early=$!
run_half "${NODES[1]}" "late" "${LATE_CKPTS}" &
pid_late=$!

wait "${pid_early}"
wait "${pid_late}"

echo "Completed 16GPU split MATH-500 checkpoint sweep." >&2
echo "Output root: ${WORK_ROOT}" >&2
