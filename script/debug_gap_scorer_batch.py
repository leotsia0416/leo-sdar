import json
import os
import time

import torch
from transformers import AutoTokenizer

from gap_regen_score_worker import load_model, score_window, score_windows


def timed_call(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, time.perf_counter() - start


def proposal_signature(proposal):
    if proposal is None:
        return None
    return {
        "window_first_block_idx": proposal["window_first_block_idx"],
        "window_last_block_idx": proposal["window_last_block_idx"],
        "triggered_blocks": [
            (block["generated_block_idx"], block["proposed_tokens"])
            for block in proposal["triggered_blocks"]
        ],
        "proposed_tokens": proposal["proposed_tokens"],
        "candidate_count": proposal.get("candidate_count"),
    }


def main():
    model_path = os.environ["SDAR_GAP_SCORE_MODEL_PATH"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model, device = load_model()

    source_prompt = (
        "Solve the following arithmetic word problem carefully and show the "
        "reasoning before giving the final answer. A shop has several boxes "
        "of pencils, sells some pencils, receives another shipment, and then "
        "divides the remaining pencils equally among a group of students. "
    ) * 4
    source_ids = tokenizer(
        source_prompt, add_special_tokens=False, return_tensors="pt"
    )["input_ids"][0].tolist()
    generated_ids = tokenizer(
        "We compute the quantities step by step. The remaining amount is "
        "divided equally, so the final answer is 24.",
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0].tolist()
    generated_ids = (generated_ids * 4)[:64]

    block_length = 4
    prompt_lengths = [80, 84, 88, 92]
    payloads = [
        {
            "prompt_ids": source_ids[:prompt_length],
            "generated_ids": generated_ids,
            "block_length": block_length,
            "threshold": 0.5,
            "start_block": 1,
            "interval_blocks": 1,
            "window_blocks": 3,
            "max_tokens_per_block": 1,
            "prefix_guard_tokens": 0,
            "tail_guard_blocks": 1,
            "remask_policy": "gap_head",
            "remask_budget_ratio": 0.0,
        }
        for prompt_length in prompt_lengths
    ]

    score_windows(model, device, payloads)
    serial, serial_sec = timed_call(
        lambda: [score_window(model, device, payload) for payload in payloads]
    )
    batched, batch_sec = timed_call(
        lambda: score_windows(model, device, payloads)
    )

    signatures_match = [
        proposal_signature(single) == proposal_signature(batch)
        for single, batch in zip(serial, batched)
    ]
    score_diffs = [
        abs(float(single["best_score"]) - float(batch["best_score"]))
        for single, batch in zip(serial, batched)
        if single is not None and batch is not None
    ]
    summary = {
        "device": str(device),
        "prompt_lengths": prompt_lengths,
        "generated_length": len(generated_ids),
        "signatures_match": signatures_match,
        "max_score_abs_diff": max(score_diffs, default=0.0),
        "serial_sec": serial_sec,
        "batch_sec": batch_sec,
        "speedup": serial_sec / batch_sec,
        "serial": serial,
        "batched": batched,
    }
    print(json.dumps(summary, indent=2))
    if not all(signatures_match):
        raise SystemExit("Batched scorer changed remask decisions.")
    if summary["max_score_abs_diff"] > 1e-3:
        raise SystemExit("Batched scorer score difference exceeded tolerance.")


if __name__ == "__main__":
    main()
