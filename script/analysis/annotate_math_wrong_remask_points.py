#!/usr/bin/env python
"""Annotate candidate remask points for wrong MATH generations.

This is a heuristic postprocessor over final-output token-block traces. It does
not claim to prove the semantic first error. Instead, it marks the earliest
observable point where the wrong final answer is committed, then proposes the
preceding block window as the place to remask.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


FINAL_PATTERNS = (
    re.compile(r"\\boxed\s*\{", re.IGNORECASE),
    re.compile(r"final\s+answer", re.IGNORECASE),
    re.compile(r"answer\s+is", re.IGNORECASE),
    re.compile(r"therefore", re.IGNORECASE),
)
EQUATION_PATTERN = re.compile(
    r"(?<![A-Za-z])(-?\d[\d\s,./+*^()\\{}-]{0,80})\s*=\s*(-?\d[\d\s,./+*^()\\{}-]{0,80})(?![A-Za-z])"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _install_opencompass_path(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root / "evaluation" / "opencompass"))


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _has_complete_boxed(text: str) -> bool:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return False
    opened = 0
    saw_open = False
    for ch in text[idx:]:
        if ch == "{":
            opened += 1
            saw_open = True
        elif ch == "}":
            opened -= 1
            if saw_open and opened == 0:
                return True
    return False


def _extract_numbers(text: str) -> list[str]:
    return [item.replace(",", "") for item in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]


def _normalize_answer_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).strip().lower()


def _find_repetition(text: str) -> dict[str, Any] | None:
    compact = re.sub(r"\s+", " ", text[-512:]).strip()
    if len(compact) < 40:
        return None
    for width in (12, 16, 24, 32, 48):
        for start in range(max(0, len(compact) - 256), max(0, len(compact) - width * 3)):
            piece = compact[start : start + width]
            if len(piece.strip()) < width // 2:
                continue
            if compact.count(piece) >= 3:
                return {"ngram": piece, "width": width, "count": compact.count(piece)}
    return None


def _load_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return list(_read_jsonl(path))


def _latexish_to_sympy(expr: str) -> str:
    expr = str(expr)
    expr = expr.replace(",", "")
    expr = expr.replace("\\left", "").replace("\\right", "")
    expr = expr.replace("\\cdot", "*").replace("\\times", "*")
    expr = expr.replace("^", "**")
    expr = expr.replace("{", "(").replace("}", ")")
    expr = re.sub(r"\\frac\s*\(([^()]+)\)\s*\(([^()]+)\)", r"(\1)/(\2)", expr)
    expr = re.sub(r"\\sqrt\s*\(([^()]+)\)", r"sqrt(\1)", expr)
    expr = re.sub(r"[^0-9+\-*/(). sqrt]", "", expr)
    return expr.strip()


def _safe_eval_number(expr: str):
    try:
        import sympy as sp

        parsed = sp.sympify(_latexish_to_sympy(expr), evaluate=True)
        if parsed.free_symbols:
            return None
        return sp.N(parsed)
    except Exception:
        return None


def _find_invalid_equation(text: str) -> dict[str, Any] | None:
    try:
        import sympy as sp
    except Exception:
        sp = None
    for match in EQUATION_PATTERN.finditer(text):
        left_raw = match.group(1).strip()
        right_raw = match.group(2).strip()
        if not re.search(r"[+*/^\\]|-\d|\d\s*-", left_raw + right_raw):
            continue
        left = _safe_eval_number(left_raw)
        right = _safe_eval_number(right_raw)
        if left is None or right is None:
            continue
        is_equal = bool(sp.Abs(left - right) < 1e-9) if sp is not None else abs(float(left) - float(right)) < 1e-9
        if not is_equal:
            return {
                "equation": match.group(0),
                "left": left_raw,
                "right": right_raw,
                "left_value": str(left),
                "right_value": str(right),
                "char_start": match.start(),
                "char_end": match.end(),
            }
    return None


def _first_invalid_equation_step(trace: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | tuple[None, None]:
    previous_text = ""
    for step in trace:
        current_text = str(step.get("current_text", ""))
        new_text = current_text[len(previous_text) :] if current_text.startswith(previous_text) else current_text
        invalid = _find_invalid_equation(new_text)
        if invalid is None:
            invalid = _find_invalid_equation(current_text[-512:])
        if invalid is not None:
            return step, invalid
        previous_text = current_text
    return None, None


def _first_step_matching(trace: list[dict[str, Any]], predicate) -> dict[str, Any] | None:
    for step in trace:
        if predicate(str(step.get("current_text", ""))):
            return step
    return None


def _candidate_from_commit_step(commit_step: int | None, final_step: int, window_blocks: int):
    if commit_step is None:
        commit_step = final_step
    start = max(1, commit_step - window_blocks + 1)
    return {
        "target_step": commit_step,
        "window_start_step": start,
        "window_end_step": commit_step,
        "window_blocks": commit_step - start + 1,
    }


def annotate_record(record: dict[str, Any], window_blocks: int) -> dict[str, Any]:
    trace_path = Path(record.get("trace_path", ""))
    trace = _load_trace(trace_path)
    final_step = int(trace[-1].get("step", 1)) if trace else int(record.get("steps", 1) or 1)
    pred_answer = str(record.get("pred_answer", ""))
    gold_answer = str(record.get("gold_answer", ""))
    output = str(record.get("output", ""))
    pred_norm = _normalize_answer_text(pred_answer)
    gold_norm = _normalize_answer_text(gold_answer)

    first_boxed = _first_step_matching(trace, _has_complete_boxed)
    first_final_phrase = _first_step_matching(
        trace,
        lambda text: any(pattern.search(text) for pattern in FINAL_PATTERNS),
    )
    first_pred_answer = None
    if pred_norm:
        first_pred_answer = _first_step_matching(
            trace,
            lambda text: pred_norm in _normalize_answer_text(text),
        )

    gold_numbers = set(_extract_numbers(gold_answer))
    first_suspicious_number = None
    if gold_numbers:
        for step in trace:
            text = str(step.get("current_text", ""))
            if not any(pattern.search(text) for pattern in FINAL_PATTERNS):
                continue
            numbers = _extract_numbers(text[-256:])
            if numbers and numbers[-1] not in gold_numbers:
                first_suspicious_number = step
                break

    invalid_equation_step, invalid_equation = _first_invalid_equation_step(trace)

    repetition = _find_repetition(output)
    if invalid_equation_step is not None:
        commit_step = int(invalid_equation_step["step"])
        reason = "invalid_arithmetic_equation"
        confidence = "high"
    elif first_boxed is not None and pred_norm != gold_norm:
        commit_step = int(first_boxed["step"])
        reason = "wrong_boxed_answer_committed"
        confidence = "high"
    elif first_suspicious_number is not None:
        commit_step = int(first_suspicious_number["step"])
        reason = "final_region_number_differs_from_gold"
        confidence = "medium"
    elif first_pred_answer is not None:
        commit_step = int(first_pred_answer["step"])
        reason = "wrong_pred_answer_first_appears"
        confidence = "medium"
    elif first_final_phrase is not None:
        commit_step = int(first_final_phrase["step"])
        reason = "final_answer_region_without_correct_boxed_answer"
        confidence = "medium"
    elif repetition is not None:
        commit_step = final_step
        reason = "repetitive_generation_tail"
        confidence = "low"
    else:
        commit_step = final_step
        reason = "no_clear_commit_point_use_tail_window"
        confidence = "low"

    candidate = _candidate_from_commit_step(commit_step, final_step, window_blocks)
    return {
        "sample_index": record.get("sample_index"),
        "subject": record.get("subject"),
        "level": record.get("level"),
        "source": record.get("source"),
        "gold_answer": gold_answer,
        "pred_answer": pred_answer,
        "generated_tokens": record.get("generated_tokens"),
        "steps": record.get("steps"),
        "trace_path": str(trace_path),
        "annotation_reason": reason,
        "annotation_confidence": confidence,
        "candidate_remask": candidate,
        "first_boxed_step": int(first_boxed["step"]) if first_boxed else None,
        "first_final_phrase_step": int(first_final_phrase["step"]) if first_final_phrase else None,
        "first_pred_answer_step": int(first_pred_answer["step"]) if first_pred_answer else None,
        "first_suspicious_number_step": (
            int(first_suspicious_number["step"]) if first_suspicious_number else None
        ),
        "invalid_equation_step": int(invalid_equation_step["step"]) if invalid_equation_step else None,
        "invalid_equation": invalid_equation,
        "repetition": repetition,
        "question": record.get("question"),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrong-outputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--window-blocks", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _install_opencompass_path(_repo_root())
    rows = []
    reason_counts: dict[str, int] = {}
    confidence_counts: dict[str, int] = {}
    for idx, record in enumerate(_read_jsonl(args.wrong_outputs)):
        if args.limit is not None and idx >= args.limit:
            break
        annotation = annotate_record(record, args.window_blocks)
        rows.append(annotation)
        reason_counts[annotation["annotation_reason"]] = reason_counts.get(annotation["annotation_reason"], 0) + 1
        confidence_counts[annotation["annotation_confidence"]] = confidence_counts.get(annotation["annotation_confidence"], 0) + 1

    total = _write_jsonl(args.output, rows)
    summary = {
        "total_annotations": total,
        "window_blocks": args.window_blocks,
        "reason_counts": reason_counts,
        "confidence_counts": confidence_counts,
        "output": str(args.output),
    }
    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
