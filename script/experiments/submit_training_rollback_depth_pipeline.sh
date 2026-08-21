#!/usr/bin/env bash
#SBATCH -A MST114566
#SBATCH -J sdar_rollback_depth
#SBATCH -p normal,normal2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --time=2-00:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/train_rollback_depth_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/train_rollback_depth_%j.err

set -euo pipefail

REPO_ROOT="${SDAR_REPO_ROOT:-/work/leotsia0416/projects/SDAR}"
cd "${REPO_ROOT}"
mkdir -p "${REPO_ROOT}/logs"

job_id="${SLURM_JOB_ID:-local}"
pipeline_root="${ROLLBACK_PIPELINE_OUTPUT_ROOT:-${REPO_ROOT}/checkpoint/rollback_depth_pipeline_${job_id}}"
stage1_dir="${ROLLBACK_STAGE1_OUTPUT_DIR:-${pipeline_root}/stage1_remask_warmup}"
stage2_dir="${ROLLBACK_STAGE2_OUTPUT_DIR:-${pipeline_root}/stage2_depth_policy}"
stage1_checkpoint_override="${ROLLBACK_STAGE1_CHECKPOINT:-}"

base_model_path="${TRAIN_MODEL_PATH:-${REPO_ROOT}/Models/SDAR-1.7B-Chat-}"
dataset_name="${TRAIN_DATASET:-math_train_hard_boxed_prompt_local}"
top_k="${ROLLBACK_WARMUP_TOP_K:-50}"

run_stage() {
    local stage_name="$1"
    shift
    echo "[rollback-depth-pipeline] starting ${stage_name} at $(date)"
    env "$@" bash script/training.sh
    echo "[rollback-depth-pipeline] finished ${stage_name} at $(date)"
}

latest_checkpoint() {
    local output_dir="$1"
    find "${output_dir}" -maxdepth 1 -type d -name "checkpoint-*" | sort -V | tail -n 1
}

if [[ -n "${stage1_checkpoint_override}" ]]; then
    stage1_checkpoint="${stage1_checkpoint_override}"
    echo "[rollback-depth-pipeline] using existing stage1 checkpoint: ${stage1_checkpoint}"
else
run_stage "stage1_remask_head_warmup" \
    TRAIN_MODEL_PATH="${base_model_path}" \
    TRAIN_OUTPUT_DIR="${stage1_dir}" \
    TRAIN_DATASET="${dataset_name}" \
    TRAIN_RUN_NAME_BASE="${ROLLBACK_STAGE1_RUN_NAME:-sdar_1p7b_rollback_stage1_remask_warmup}" \
    TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE="${ROLLBACK_STAGE1_PER_DEVICE_TRAIN_BATCH_SIZE:-4}" \
    TRAIN_GRADIENT_ACCUMULATION_STEPS="${ROLLBACK_STAGE1_GRADIENT_ACCUMULATION_STEPS:-4}" \
    TRAIN_HEAD_ONLY=true \
    HEAD_ONLY_TRAINABLE_MODULES=gap_remask_head \
        TRAIN_GAP_TRAINING_MODE=remask \
        TRAIN_GAP_REMASK_SUPERVISION="${ROLLBACK_WARMUP_SUPERVISION:-hard_mismatch}" \
        TRAIN_GAP_REMASK_LOSS_WEIGHT="${ROLLBACK_WARMUP_REMASK_LOSS_WEIGHT:-0.05}" \
        TRAIN_GAP_DIFFUSION_LOSS_WEIGHT="${ROLLBACK_WARMUP_DIFFUSION_LOSS_WEIGHT:-0.3}" \
        TRAIN_GAP_GRPO_LOSS_WEIGHT=0.0 \
        TRAIN_GAP_REMASK_WARMUP_CORRUPTION_MODE=topk_visible_replace \
        TRAIN_GAP_REMASK_WARMUP_MASK_PROB="${ROLLBACK_WARMUP_MASK_PROB:-0.5}" \
        TRAIN_GAP_REMASK_WARMUP_REPLACE_RATIO="${ROLLBACK_WARMUP_REPLACE_RATIO:-0.15}" \
        TRAIN_GAP_REMASK_WARMUP_TEMPERATURE="${ROLLBACK_WARMUP_TEMPERATURE:-0.7}" \
        TRAIN_GAP_REMASK_WARMUP_TOP_K="${top_k}" \
        TRAIN_GAP_REMASK_WARMUP_TOP_P="${ROLLBACK_WARMUP_TOP_P:-1.0}" \
        TRAIN_GAP_GRPO_CANDIDATE_WINDOW_BLOCKS="${ROLLBACK_MAX_BLOCKS:-8}" \
        TRAIN_GAP_ROLLBACK_MAX_BLOCKS="${ROLLBACK_MAX_BLOCKS:-8}" \
        SDAR_GAP_REMASK_THRESHOLD_SCHEDULE="0.00:${ROLLBACK_STAGE1_REMASK_THRESHOLD:-0.30},1.00:${ROLLBACK_STAGE1_REMASK_THRESHOLD:-0.30}" \
        SDAR_GAP_REMASK_LOSS_WEIGHT_SCHEDULE="0.00:${ROLLBACK_WARMUP_REMASK_LOSS_WEIGHT:-0.05},1.00:${ROLLBACK_WARMUP_REMASK_LOSS_WEIGHT:-0.05}" \
        SDAR_GAP_GRPO_LOSS_WEIGHT_SCHEDULE="0.00:0.0,1.00:0.0" \
        TRAIN_NUM_TRAIN_EPOCHS="${ROLLBACK_STAGE1_EPOCHS:-1}"

    stage1_checkpoint="$(latest_checkpoint "${stage1_dir}")"
fi
if [[ -z "${stage1_checkpoint}" ]]; then
    echo "No checkpoint-* directory found under ${stage1_dir}; cannot start stage2." >&2
    exit 1
fi

run_stage "stage2_rollback_depth_policy_rl" \
    TRAIN_MODEL_PATH="${stage1_checkpoint}" \
    TRAIN_OUTPUT_DIR="${stage2_dir}" \
    TRAIN_DATASET="${dataset_name}" \
    TRAIN_RUN_NAME_BASE="${ROLLBACK_STAGE2_RUN_NAME:-sdar_1p7b_rollback_stage2_depth_policy}" \
    TRAIN_PER_DEVICE_TRAIN_BATCH_SIZE="${ROLLBACK_STAGE2_PER_DEVICE_TRAIN_BATCH_SIZE:-4}" \
    TRAIN_GRADIENT_ACCUMULATION_STEPS="${ROLLBACK_STAGE2_GRADIENT_ACCUMULATION_STEPS:-4}" \
    TRAIN_HEAD_ONLY=true \
    HEAD_ONLY_TRAINABLE_MODULES=rollback_policy_head \
    TRAIN_GAP_TRAINING_MODE=remask \
    TRAIN_GAP_REMASK_LOSS_WEIGHT=0.0 \
    TRAIN_GAP_DIFFUSION_LOSS_WEIGHT="${ROLLBACK_STAGE2_DIFFUSION_LOSS_WEIGHT:-0.0}" \
    TRAIN_GAP_GRPO_LOSS_WEIGHT="${ROLLBACK_STAGE2_GRPO_LOSS_WEIGHT:-1.0}" \
    TRAIN_GAP_GRPO_ACTION_GRANULARITY=rollback_depth \
    TRAIN_GAP_GRPO_NUM_SAMPLES="${ROLLBACK_STAGE2_NUM_SAMPLES:-4}" \
    TRAIN_GAP_GRPO_NUM_PARENTS="${ROLLBACK_STAGE2_NUM_PARENTS:-1}" \
    TRAIN_GAP_GRPO_MIN_VISIBLE_BLOCKS="${ROLLBACK_MAX_BLOCKS:-8}" \
    TRAIN_GAP_GRPO_FIXED_VISIBLE_BLOCKS=true \
    TRAIN_GAP_GRPO_CANDIDATE_WINDOW_BLOCKS="${ROLLBACK_MAX_BLOCKS:-8}" \
    TRAIN_GAP_GRPO_DENSE_REWARD_WEIGHT="${ROLLBACK_DENSE_REWARD_WEIGHT:-0.0}" \
    TRAIN_GAP_GRPO_TERMINAL_REWARD_WEIGHT="${ROLLBACK_TERMINAL_REWARD_WEIGHT:-1.0}" \
    TRAIN_GAP_GRPO_FORMAT_REWARD_WEIGHT="${ROLLBACK_FORMAT_REWARD_WEIGHT:-0.0}" \
    TRAIN_GAP_GRPO_REMASK_PENALTY=0.0 \
    TRAIN_GAP_GRPO_MIXED_TERMINAL_FILTER="${ROLLBACK_MIXED_TERMINAL_FILTER:-false}" \
    TRAIN_GAP_GRPO_ROLLOUT_TEMPERATURE="${ROLLBACK_STAGE2_ROLLOUT_TEMPERATURE:-0.7}" \
    TRAIN_GAP_GRPO_ROLLOUT_TOP_K="${ROLLBACK_STAGE2_ROLLOUT_TOP_K:-0}" \
    TRAIN_GAP_GRPO_ROLLOUT_TOP_P="${ROLLBACK_STAGE2_ROLLOUT_TOP_P:-0.95}" \
    TRAIN_GAP_REMASK_THRESHOLD="${ROLLBACK_REMASK_THRESHOLD:-0.3}" \
    TRAIN_GAP_ROLLBACK_MAX_BLOCKS="${ROLLBACK_MAX_BLOCKS:-8}" \
    TRAIN_GAP_ROLLBACK_AGE_THRESHOLD_SLOPE="${ROLLBACK_AGE_THRESHOLD_SLOPE:-0.03}" \
    TRAIN_GAP_ROLLBACK_TOKEN_COST="${ROLLBACK_TOKEN_COST:-0.001}" \
    TRAIN_GAP_ROLLBACK_DEPTH_COST="${ROLLBACK_DEPTH_COST:-0.01}" \
    TRAIN_GAP_ROLLBACK_CHURN_COST="${ROLLBACK_CHURN_COST:-0.0}" \
    SDAR_GAP_REMASK_THRESHOLD_SCHEDULE="0.00:${ROLLBACK_REMASK_THRESHOLD:-0.30},1.00:${ROLLBACK_REMASK_THRESHOLD:-0.30}" \
    SDAR_GAP_REMASK_LOSS_WEIGHT_SCHEDULE="0.00:0.0,1.00:0.0" \
    SDAR_GAP_GRPO_LOSS_WEIGHT_SCHEDULE="0.00:${ROLLBACK_STAGE2_GRPO_LOSS_WEIGHT:-1.0},1.00:${ROLLBACK_STAGE2_GRPO_LOSS_WEIGHT:-1.0}" \
    TRAIN_NUM_TRAIN_EPOCHS="${ROLLBACK_STAGE2_EPOCHS:-1}"

echo "[rollback-depth-pipeline] outputs:"
echo "  stage1: ${stage1_dir}"
echo "  stage2: ${stage2_dir}"
