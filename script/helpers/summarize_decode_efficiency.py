#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def fmt(value):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_remask_map(trace_records):
    mapping = {}
    for record in trace_records:
        input_payload = record.get("input") or []
        if not input_payload:
            continue
        prompt = input_payload[0].get("prompt")
        if not prompt:
            continue
        mapping[prompt] = {
            "steps_with_remask": int(record.get("steps_with_remask", 0)),
            "total_remasked_tokens": int(record.get("total_remasked_tokens", 0)),
        }
    return mapping


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize decode efficiency traces.")
    parser.add_argument("efficiency_path", help="Path to decode efficiency jsonl.")
    parser.add_argument("--remask-trace", default="", help="Optional remask trace jsonl for joining per-example remask stats.")
    parser.add_argument("--output", default="", help="Optional output path. Defaults to stdout only.")
    return parser.parse_args()


def main():
    args = parse_args()
    efficiency_path = Path(args.efficiency_path)
    records = load_jsonl(efficiency_path)
    remask_map = {}
    if args.remask_trace:
        remask_path = Path(args.remask_trace)
        if remask_path.is_file():
            remask_map = build_remask_map(load_jsonl(remask_path))

    num_batches = len(records)
    num_examples = sum(int(record.get("batch_size", 0)) for record in records)
    total_wall_time_sec = sum(float(record.get("wall_time_sec", 0.0)) for record in records)
    total_forward_calls = sum(int(record.get("forward_calls_batch_delta", 0)) for record in records)
    total_prefill_forward_calls = sum(int(record.get("prefill_forward_calls", 0)) for record in records)
    total_decode_forward_calls = sum(int(record.get("decode_forward_calls", 0)) for record in records)
    total_generated_blocks = sum(int(record.get("generated_blocks", 0)) for record in records)
    total_generated_token_slots = sum(int(record.get("generated_token_slots", 0)) for record in records)

    prompt_token_counts = []
    final_output_token_counts = []
    final_output_char_counts = []
    example_wall_time_estimates = []
    example_forward_estimates = []
    remask_steps = []
    remask_tokens = []
    remask_hits = 0
    missing_remask_prompts = 0
    batch_sizes = set()

    for record in records:
        batch_size = int(record.get("batch_size", 0))
        batch_sizes.add(batch_size)
        prompts = record.get("prompts") or []
        prompt_counts = record.get("prompt_token_counts") or []
        output_counts = record.get("final_output_token_counts") or []
        char_counts = record.get("final_output_char_counts") or []
        wall_time_sec = float(record.get("wall_time_sec", 0.0))
        forward_delta = int(record.get("forward_calls_batch_delta", 0))

        prompt_token_counts.extend(int(v) for v in prompt_counts)
        final_output_token_counts.extend(int(v) for v in output_counts)
        final_output_char_counts.extend(int(v) for v in char_counts)

        if batch_size > 0:
            example_wall_time_estimates.extend([wall_time_sec / batch_size] * batch_size)
            example_forward_estimates.extend([forward_delta / batch_size] * batch_size)

        for prompt in prompts:
            stats = remask_map.get(prompt)
            if stats is None:
                if remask_map:
                    missing_remask_prompts += 1
                continue
            steps = int(stats["steps_with_remask"])
            tokens = int(stats["total_remasked_tokens"])
            remask_steps.append(steps)
            remask_tokens.append(tokens)
            if tokens > 0:
                remask_hits += 1

    total_final_output_tokens = sum(final_output_token_counts)
    total_prompt_tokens = sum(prompt_token_counts)
    total_final_output_chars = sum(final_output_char_counts)

    lines = [
        f"efficiency_path={efficiency_path}",
        f"num_batches={num_batches}",
        f"num_examples={num_examples}",
        f"batch_sizes={sorted(batch_sizes)}",
        f"total_wall_time_sec={fmt(total_wall_time_sec)}",
        f"total_forward_calls={total_forward_calls}",
        f"total_prefill_forward_calls={total_prefill_forward_calls}",
        f"total_decode_forward_calls={total_decode_forward_calls}",
        f"total_generated_blocks={total_generated_blocks}",
        f"total_generated_token_slots={total_generated_token_slots}",
        f"total_prompt_tokens={total_prompt_tokens}",
        f"total_final_output_tokens={total_final_output_tokens}",
        f"total_final_output_chars={total_final_output_chars}",
        f"overall_tokens_per_sec={fmt(total_final_output_tokens / total_wall_time_sec if total_wall_time_sec > 0 else None)}",
        f"overall_prompt_plus_output_tokens_per_sec={fmt((total_prompt_tokens + total_final_output_tokens) / total_wall_time_sec if total_wall_time_sec > 0 else None)}",
        f"overall_tokens_per_forward={fmt(total_final_output_tokens / total_forward_calls if total_forward_calls > 0 else None)}",
        f"overall_wall_time_per_forward_sec={fmt(total_wall_time_sec / total_forward_calls if total_forward_calls > 0 else None)}",
        f"avg_prompt_tokens_per_example={fmt(total_prompt_tokens / num_examples if num_examples > 0 else None)}",
        f"avg_final_output_tokens_per_example={fmt(total_final_output_tokens / num_examples if num_examples > 0 else None)}",
        f"avg_final_output_chars_per_example={fmt(total_final_output_chars / num_examples if num_examples > 0 else None)}",
        f"avg_forward_calls_per_example={fmt(total_forward_calls / num_examples if num_examples > 0 else None)}",
        f"avg_prefill_forward_calls_per_example={fmt(total_prefill_forward_calls / num_examples if num_examples > 0 else None)}",
        f"avg_decode_forward_calls_per_example={fmt(total_decode_forward_calls / num_examples if num_examples > 0 else None)}",
        f"avg_generated_blocks_per_example={fmt(total_generated_blocks / num_examples if num_examples > 0 else None)}",
        f"avg_generated_token_slots_per_example={fmt(total_generated_token_slots / num_examples if num_examples > 0 else None)}",
        f"p50_wall_time_per_example_est_sec={fmt(percentile(example_wall_time_estimates, 0.5))}",
        f"p90_wall_time_per_example_est_sec={fmt(percentile(example_wall_time_estimates, 0.9))}",
        f"p50_forward_calls_per_example_est={fmt(percentile(example_forward_estimates, 0.5))}",
        f"p90_forward_calls_per_example_est={fmt(percentile(example_forward_estimates, 0.9))}",
    ]

    if remask_map:
        total_remask_steps = sum(remask_steps)
        total_remasked_tokens = sum(remask_tokens)
        lines.extend([
            f"joined_remask_examples={len(remask_steps)}",
            f"missing_remask_prompts={missing_remask_prompts}",
            f"remask_hit_examples={remask_hits}",
            f"total_remask_steps={total_remask_steps}",
            f"total_remasked_tokens={total_remasked_tokens}",
            f"avg_remask_steps_per_example={fmt(total_remask_steps / len(remask_steps) if remask_steps else None)}",
            f"avg_remasked_tokens_per_example={fmt(total_remasked_tokens / len(remask_tokens) if remask_tokens else None)}",
            f"avg_remasked_tokens_per_hit={fmt(total_remasked_tokens / remask_hits if remask_hits > 0 else None)}",
            f"remask_hit_rate={fmt(remask_hits / len(remask_steps) if remask_steps else None)}",
            f"recompute_ratio_vs_final_output={fmt(total_remasked_tokens / total_final_output_tokens if total_final_output_tokens > 0 else None)}",
        ])

    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
