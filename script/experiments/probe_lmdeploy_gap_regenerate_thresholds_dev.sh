#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="${SDAR_REPO_ROOT:-/work/leotsia0416/projects/SDAR}"
RUNNER="${REPO_ROOT}/script/experiments/run_lmdeploy_gap_regenerate_gsm8k_uv.sh"
MODEL_PATH="${SDAR_MODEL_PATH:-${REPO_ROOT}/checkpoint/grpo_from_remask_head_ref_only_90861/checkpoint-450}"
THRESHOLDS="${SDAR_PROBE_THRESHOLDS:-0.51 0.52 0.53 0.54}"
TEST_RANGE="${SDAR_TEST_RANGE:-[0:128]}"
JOB_TAG="${SLURM_JOB_ID:-local}"
PROBE_ROOT="${SDAR_PROBE_ROOT:-${REPO_ROOT}/outputs/eval-lmdeploy-gap-regenerate-threshold-probe-bs16-dev/job${JOB_TAG}}"

mkdir -p "${PROBE_ROOT}"

for threshold in ${THRESHOLDS}; do
  threshold_tag="${threshold//./_}"
  echo "=== threshold-${threshold} ===" >&2
  SDAR_MODEL_NAME="checkpoint-450" \
  SDAR_TEST_RANGE="${TEST_RANGE}" \
  SDAR_REMASK_THRESHOLD="${threshold}" \
  SDAR_INFER_BATCH_SIZE="${SDAR_INFER_BATCH_SIZE:-16}" \
  SDAR_GAP_SCORE_BATCH_SIZE="${SDAR_GAP_SCORE_BATCH_SIZE:-4}" \
  SDAR_LMDEPLOY_GAP_SCORE_DEVICE="${SDAR_LMDEPLOY_GAP_SCORE_DEVICE:-cuda:1}" \
  SDAR_WORK_DIR="${PROBE_ROOT}/rt${threshold_tag}" \
  bash "${RUNNER}" "${MODEL_PATH}"
done

"${REPO_ROOT}/.venv/bin/python" - "${PROBE_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = []
for trace_path in sorted(root.glob("rt*/regenerate_trace.jsonl")):
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
    result_paths = list(trace_path.parent.glob("**/results/*/gsm8k.json"))
    accuracy = None
    correct = None
    total = None
    if result_paths:
        data = json.loads(result_paths[-1].read_text())
        details = data.get("details", [])
        total = len(details)
        correct = sum(bool(row["correct"][0]) for row in details)
        accuracy = 100.0 * correct / total if total else None
    summary.append(
        {
            "threshold": trace_path.parent.name.removeprefix("rt").replace("_", "."),
            "rows": len(rows),
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "proposed_steps": sum(row.get("proposed_steps", 0) for row in rows),
            "proposed_tokens": sum(row.get("proposed_tokens", 0) for row in rows),
            "applied_rollbacks": sum(row.get("applied_rollbacks", 0) for row in rows),
            "applied_rollback_tokens": sum(row.get("applied_rollback_tokens", 0) for row in rows),
            "elapsed_sec": rows[-1].get("elapsed_sec") if rows else None,
            "score_payloads": rows[-1].get("gap_score_payloads") if rows else None,
            "score_micro_batches": rows[-1].get("gap_score_micro_batches") if rows else None,
        }
    )

summary_path = root / "summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
