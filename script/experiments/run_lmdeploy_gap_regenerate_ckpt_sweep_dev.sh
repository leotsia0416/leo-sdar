#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${SDAR_REPO_ROOT:-/work/leotsia0416/projects/SDAR}"
RUNNER="${REPO_ROOT}/script/experiments/run_lmdeploy_gap_regenerate_gsm8k_uv.sh"
CKPT_ROOT="${SDAR_CKPT_ROOT:-${REPO_ROOT}/checkpoint/grpo_from_remask_head_ref_only_90861}"
CKPTS="${SDAR_CKPTS:-350 400 450 500 550}"
JOB_TAG="${SLURM_JOB_ID:-local}"
REMASK_THRESHOLD_TAG="${SDAR_REMASK_THRESHOLD:-0.50}"
REMASK_THRESHOLD_TAG="${REMASK_THRESHOLD_TAG//./_}"
SWEEP_ROOT="${SDAR_SWEEP_ROOT:-${REPO_ROOT}/outputs/eval-lmdeploy-gap-regenerate-ckpt-sweep-bs16-dev-rt${REMASK_THRESHOLD_TAG}/job${JOB_TAG}}"

mkdir -p "${SWEEP_ROOT}"

for step in ${CKPTS}; do
  model_path="${CKPT_ROOT}/checkpoint-${step}"
  if [[ ! -f "${model_path}/config.json" ]]; then
    echo "skip missing checkpoint: ${model_path}" >&2
    continue
  fi

  echo "=== checkpoint-${step} ===" >&2
  SDAR_MODEL_NAME="checkpoint-${step}" \
  SDAR_INFER_BATCH_SIZE="${SDAR_INFER_BATCH_SIZE:-16}" \
  SDAR_GAP_SCORE_BATCH_SIZE="${SDAR_GAP_SCORE_BATCH_SIZE:-4}" \
  SDAR_LMDEPLOY_GAP_SCORE_DEVICE="${SDAR_LMDEPLOY_GAP_SCORE_DEVICE:-cuda:1}" \
  SDAR_WORK_DIR="${SWEEP_ROOT}/checkpoint-${step}" \
  bash "${RUNNER}" "${model_path}"
done

"${REPO_ROOT}/.venv/bin/python" - "${SWEEP_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = []
for result_path in sorted(root.glob("checkpoint-*/**/results/*/gsm8k.json")):
    data = json.loads(result_path.read_text())
    details = data.get("details", [])
    correct = sum(bool(row["correct"][0]) for row in details)
    total = len(details)
    ckpt = result_path.relative_to(root).parts[0]
    trace_path = root / ckpt / "regenerate_trace.jsonl"
    trace = {}
    if trace_path.exists():
        rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
        if rows:
            trace = {
                "elapsed_sec": rows[-1].get("elapsed_sec"),
                "score_requests": rows[-1].get("gap_score_requests"),
                "score_payloads": rows[-1].get("gap_score_payloads"),
                "score_micro_batches": rows[-1].get("gap_score_micro_batches"),
                "applied_rollbacks": sum(row.get("applied_rollbacks", 0) for row in rows),
                "proposed_steps": sum(row.get("proposed_steps", 0) for row in rows),
            }
    summary.append(
        {
            "checkpoint": ckpt,
            "correct": correct,
            "total": total,
            "accuracy": 100.0 * correct / total if total else None,
            "result_path": str(result_path),
            **trace,
        }
    )

summary_path = root / "summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
