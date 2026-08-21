#!/bin/bash
#SBATCH -A MST114566
#SBATCH -J SDAR_grpo_eval
#SBATCH -p 8gpus
#SBATCH --nodes=1
#SBATCH --gres=gpu:H200:8
#SBATCH --cpus-per-task=56
#SBATCH --time=20:00:00
#SBATCH -o /work/leotsia0416/projects/SDAR/logs/test_gap_hf_grpo_ckpt_sweep_%j.out
#SBATCH -e /work/leotsia0416/projects/SDAR/logs/test_gap_hf_grpo_ckpt_sweep_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=leotsia.ee13@nycu.edu.tw

set -euo pipefail

REPO_ROOT="/work/leotsia0416/projects/SDAR"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
JOB_TAG="${SLURM_JOB_ID:-local}"
BASELINE_MODEL_PATH="${SDAR_BASELINE_MODEL_PATH:-${REPO_ROOT}/training/model/SDAR-1.7B-Chat}"
GRPO_ROOT="${SDAR_GRPO_CKPT_ROOT:-${REPO_ROOT}/checkpoint/grpo_from_remask_head_%j}"
REMASK_POLICY="${SDAR_REMASK_METHOD_POLICY:-gap_head}"
REMASK_THRESHOLD="${SDAR_REMASK_METHOD_THRESHOLD:-0.5}"
WORK_ROOT="${SDAR_GRPO_SWEEP_WORK_ROOT:-${REPO_ROOT}/evaluation/opencompass/outputs/eval-grpo-ckpt-sweep-${RUN_STAMP}_job${JOB_TAG}}"

CKPT_DIRS=(
  "${GRPO_ROOT}/checkpoint-400"
  "${GRPO_ROOT}/checkpoint-450"
  "${GRPO_ROOT}/checkpoint-500"
  "${GRPO_ROOT}"
)
CKPT_LABELS=(
  "ckpt400"
  "ckpt450"
  "ckpt500"
  "final"
)

echo "GRPO checkpoint sweep baseline model: ${BASELINE_MODEL_PATH}" >&2
echo "GRPO checkpoint sweep root: ${GRPO_ROOT}" >&2
echo "GRPO checkpoint sweep output: ${WORK_ROOT}" >&2

for path in "${CKPT_DIRS[@]}"; do
  if [[ ! -d "${path}" ]]; then
    echo "Missing checkpoint path: ${path}" >&2
    exit 1
  fi
done

run_case() {
  local label="$1"
  local model_path="$2"
  local policy="$3"
  local threshold="$4"
  local backend="$5"
  local work_dir="${WORK_ROOT%/}/${label}"

  cd "${REPO_ROOT}"
  export SDAR_MODEL_PATH="${model_path}"
  export SDAR_FULL_DATASET=true
  export SDAR_EVAL_SCOPE="gsm8k"
  export SDAR_USE_REMASK="true"
  export SDAR_EVAL_CONFIG="configs/eval_sdar_gap_hf.py"
  export SDAR_REMASK_POLICY="${policy}"
  export SDAR_REMASK_THRESHOLD="${threshold}"
  export SDAR_REMASK_SCORE_BACKEND="${backend}"
  export SDAR_MAX_REMASK_CANDIDATES="${SDAR_GAP_HEAD_MAX_REMASK_CANDIDATES:-1}"
  export SDAR_REMASK_BUDGET_RATIO="${SDAR_GAP_HEAD_REMASK_BUDGET_RATIO:-0.0}"
  export SDAR_REMASK_START_TOKENS="${SDAR_GAP_HEAD_REMASK_START_TOKENS:-64}"
  export SDAR_REMASK_PREFIX_GUARD_TOKENS="${SDAR_GAP_HEAD_REMASK_PREFIX_GUARD_TOKENS:-64}"
  export SDAR_REMASK_TAIL_GUARD_BLOCKS="${SDAR_GAP_HEAD_REMASK_TAIL_GUARD_BLOCKS:-0}"
  export SDAR_WORK_DIR="${work_dir}"
  export SDAR_RECORD_REMASK=true

  echo "[${label}] model=${model_path} policy=${policy} threshold=${threshold} backend=${backend} work_dir=${work_dir}" >&2
  bash "${REPO_ROOT}/script/test_gap.sh"
}

run_case "baseline" "${BASELINE_MODEL_PATH}" "none" "1.0" "confidence"

BASE_RESULTS="$(find "${WORK_ROOT}/baseline" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"
if [[ -z "${BASE_RESULTS}" ]]; then
  echo "Failed to locate baseline gsm8k.json under ${WORK_ROOT}/baseline" >&2
  exit 1
fi

for idx in "${!CKPT_DIRS[@]}"; do
  label="${CKPT_LABELS[$idx]}"
  ckpt_path="${CKPT_DIRS[$idx]}"

  run_case "${label}" "${ckpt_path}" "${REMASK_POLICY}" "${REMASK_THRESHOLD}" "head"

  REMASK_RESULTS="$(find "${WORK_ROOT}/${label}" -path '*/results/*/gsm8k.json' -type f | sort | tail -n 1)"
  REMASK_TRACE="$(find "${WORK_ROOT}/${label}" -path '*/summary/remask_trace.jsonl' -type f | sort | tail -n 1)"

  python "${REPO_ROOT}/script/helpers/summarize_paired_remask_eval.py" \
    --baseline-results "${BASE_RESULTS}" \
    --remask-results "${REMASK_RESULTS}" \
    --remask-trace "${REMASK_TRACE}" \
    --method-name "${label}" \
    --output-text "${WORK_ROOT}/${label}_paired_summary.txt" \
    --output-json "${WORK_ROOT}/${label}_paired_summary.json"
done

python - "${WORK_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

work_root = Path(sys.argv[1])
rows = []
for label in ("ckpt400", "ckpt450", "ckpt500", "final"):
    path = work_root / f"{label}_paired_summary.json"
    if not path.is_file():
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows.append(
        (
            label,
            payload["acc"],
            payload["damage"],
            payload["rescue"],
            payload["net"],
            payload["avg_remasked_tokens"],
        )
    )

text_lines = ["Method Acc. Dmg.↓ Res.↑ Net↑ Avg Remask Tok."]
for row in rows:
    text_lines.append(
        f"{row[0]} {row[1]:.2f} {row[2]:.2f} {row[3]:.2f} {row[4]:.2f} {row[5]:.2f}"
    )

output_path = work_root / "grpo_ckpt_sweep_summary.txt"
output_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
print(output_path)
print("\n".join(text_lines))
PY
