# LMDeploy Route

This branch carries the LMDeploy route that was debugged against `SDAR-1.7B-Chat-`
and `training_209339` on 2026-05-21.

## Core files

- `evaluation/opencompass/opencompass/models/lmdeploy_with_tf_above_v4_33.py`
  - Baseline LMDeploy wrapper.
  - Monkeypatches `SDARForCausalLM.load_weights` to ignore training-only aux heads:
    - `gap_remask_head.*`
    - `remask_value_head.*`
- `evaluation/opencompass/opencompass/models/lmdeploy_gap_remask.py`
  - Remask wrapper on top of the baseline wrapper.
- `evaluation/opencompass/opencompass/models/lmdeploy_gap_remask_patch.py`
  - Runtime patch for the current DLLM API.
- `evaluation/opencompass/configs/eval_sdar_lmdeploy.py`
  - Baseline LMDeploy eval config.
- `evaluation/opencompass/configs/eval_sdar_lmdeploy_gap_remask.py`
  - LMDeploy remask eval config.
- `script/experiments/run_lmdeploy_gap_remask_gsm8k_bs1.sh`
  - GSM8K remask launcher.

## What was verified

- Baseline LMDeploy can load `training_209339` after aux-head ignore patching.
- GSM8K baseline results observed on this route:
  - `training_209339`, `block_length=16`: `69.22`
  - `training_209339`, `block_length=4`: `78.62`
- The `block_length=4` baseline is the closer match to the original 1.7B route.

## Recommended baseline command

```bash
cd /work/leotsia0416/projects/SDAR
SDAR_MODEL_PATH=/work/leotsia0416/projects/SDAR/checkpoint/training_209339 \
SDAR_EVAL_CONFIG=configs/eval_sdar_lmdeploy.py \
SDAR_EVAL_SCOPE=gsm8k \
SDAR_INFER_BATCH_SIZE=1 \
SDAR_BLOCK_LENGTH=4 \
SDAR_MAX_NEW_TOKENS=4096 \
sbatch script/test.sh
```

## Recommended remask command

```bash
cd /work/leotsia0416/projects/SDAR
SDAR_REPO_ROOT=/work/leotsia0416/projects/SDAR \
MODEL_PATH=/work/leotsia0416/projects/SDAR/checkpoint/training_209339 \
MODEL_NAME=training_209339 \
SDAR_BLOCK_LENGTH=4 \
SDAR_INFER_BATCH_SIZE=1 \
sbatch script/experiments/run_lmdeploy_gap_remask_gsm8k_bs1.sh
```

## Operational notes

- For SDAR 1.7B, prefer `SDAR_BLOCK_LENGTH=4` unless explicitly debugging runtime compatibility.
- `block_length=16` was useful to clear loader/runtime issues, but it is not the preferred final setting.
- If LMDeploy fails to load a warmup checkpoint, first check whether new training-only heads were added and need to be ignored in `load_weights`.
