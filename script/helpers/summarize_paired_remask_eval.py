#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Optional


def load_results(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    details = payload.get("details") or []
    rows = {}
    for idx, detail in enumerate(details):
        key = detail.get("example_abbr", f"idx_{idx}")
        correct = detail.get("correct", False)
        if isinstance(correct, list):
            correct = bool(correct[0]) if correct else False
        rows[key] = bool(correct)
    return payload, rows


def load_trace(path: Optional[Path]):
    if path is None or not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def pct(value: int, total: int) -> float:
    return 100.0 * value / total if total else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-results", required=True, type=Path)
    parser.add_argument("--remask-results", required=True, type=Path)
    parser.add_argument("--remask-trace", type=Path)
    parser.add_argument("--method-name", default="Random")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-text", type=Path)
    args = parser.parse_args()

    remask_payload, remask_rows = load_results(args.remask_results)
    _, baseline_rows = load_results(args.baseline_results)
    keys = [key for key in baseline_rows if key in remask_rows]
    total = len(keys)
    if total == 0:
        raise SystemExit("No overlapping examples between baseline and remask results.")

    baseline_correct = sum(baseline_rows[key] for key in keys)
    remask_correct = sum(remask_rows[key] for key in keys)
    damage = sum(baseline_rows[key] and not remask_rows[key] for key in keys)
    rescue = sum((not baseline_rows[key]) and remask_rows[key] for key in keys)
    both_correct = sum(baseline_rows[key] and remask_rows[key] for key in keys)
    both_wrong = sum((not baseline_rows[key]) and (not remask_rows[key]) for key in keys)

    trace = load_trace(args.remask_trace)
    trace_count = len(trace)
    remask_hits = sum(int(record.get("total_remasked_tokens", 0)) > 0 for record in trace)
    remasked_tokens = sum(int(record.get("total_remasked_tokens", 0)) for record in trace)

    summary = {
        "n": total,
        "baseline_acc": pct(baseline_correct, total),
        "acc": pct(remask_correct, total),
        "damage": pct(damage, total),
        "rescue": pct(rescue, total),
        "net": pct(rescue - damage, total),
        "avg_remasked_tokens": remasked_tokens / (trace_count or total),
        "counts": {
            "baseline_correct": baseline_correct,
            "remask_correct": remask_correct,
            "damage": damage,
            "rescue": rescue,
            "net": rescue - damage,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
            "trace_count": trace_count,
            "remask_hits": remask_hits,
            "remasked_tokens": remasked_tokens,
        },
        "paths": {
            "baseline_results": str(args.baseline_results),
            "remask_results": str(args.remask_results),
            "remask_trace": str(args.remask_trace) if args.remask_trace else None,
        },
        "reported_remask_accuracy": remask_payload.get("accuracy"),
    }

    text = "\n".join(
        [
            "Method Acc. Dmg.↓ Res.↑ Net↑ Avg Remask Tok.",
            (
                f"{args.method_name} "
                f"{summary['acc']:.2f} "
                f"{summary['damage']:.2f} "
                f"{summary['rescue']:.2f} "
                f"{summary['net']:.2f} "
                f"{summary['avg_remasked_tokens']:.2f}"
            ),
            "",
            f"n={total}",
            f"baseline_acc={summary['baseline_acc']:.2f}",
            f"damage_count={damage}",
            f"rescue_count={rescue}",
            f"net_count={rescue - damage}",
            f"remask_hits={remask_hits}/{trace_count or total}",
            f"avg_remasked_tokens={summary['avg_remasked_tokens']:.4f}",
            f"remasked_tokens={remasked_tokens}",
        ]
    )

    print(text)
    if args.output_text:
        args.output_text.parent.mkdir(parents=True, exist_ok=True)
        args.output_text.write_text(text + "\n", encoding="utf-8")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
