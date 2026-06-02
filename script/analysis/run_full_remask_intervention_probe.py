#!/usr/bin/env python3
"""Offline full-block single-remask intervention probe.

For each example, build one deterministic diffusion rollout, then evaluate:
baseline terminal answer vs. rollback/remask from every generated answer block.
This is diagnostic only; it does not update model weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/work/leotsia0416/projects/SDAR/Models/SDAR-1.7B-Chat-")
    parser.add_argument("--data", default="/work/leotsia0416/projects/SDAR/training/llama_factory_sdar/data/math_train_hard_boxed_prompt_local.jsonl")
    parser.add_argument("--output-dir", default="/work/leotsia0416/projects/SDAR/outputs/full_remask_intervention_probe")
    parser.add_argument("--num-examples", type=int, default=16)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-blocks", type=int, default=50)
    parser.add_argument("--branch-batch-size", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--rollout-strategy", default="low_confidence_dynamic")
    parser.add_argument("--confidence-threshold", type=float, default=0.95)
    parser.add_argument("--include-text", action="store_true", help="Store decoded branch outputs. This can make JSONL large.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    return parser.parse_args()


def load_jsonl(path: Path, start_index: int, num_examples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for idx, line in enumerate(f):
            if idx < start_index:
                continue
            if len(rows) >= num_examples:
                break
            rows.append(json.loads(line))
    return rows


def torch_dtype(name: str):
    if name == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def encode_example(tokenizer, question: str, answer: str, max_seq_len: int, device: torch.device):
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=True,
        add_generation_prompt=True,
    )
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        answer_ids = answer_ids + [eos_id]

    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_seq_len:
        return None

    labels = [-100] * len(prompt_ids) + answer_ids
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    labels_tensor = torch.tensor(labels, dtype=torch.long, device=device).unsqueeze(0)
    position_ids = torch.arange(input_tensor.shape[1], dtype=torch.long, device=device).unsqueeze(0)
    return input_tensor, labels_tensor, position_ids, len(prompt_ids)


@torch.no_grad()
def build_full_parent_rollout(
    model,
    clean_input_ids: torch.LongTensor,
    labels: torch.LongTensor,
    position_ids: torch.LongTensor,
    num_tokens,
    temperature: float,
    top_k: int,
    top_p: float,
):
    answer_mask = labels[0].ne(-100)
    answer_block_ids, total_blocks = model._compute_gap_answer_block_ids(answer_mask)
    noisy = clean_input_ids[0].clone()
    noisy[answer_mask] = model.config.mask_token_id

    for block_idx in range(total_blocks):
        target_block_mask = answer_mask & answer_block_ids.eq(block_idx)
        if not target_block_mask.any():
            continue
        masked_indices = noisy.eq(model.config.mask_token_id) & answer_mask
        if not masked_indices.any():
            break
        proposal_ids_full, _ = model._compute_gap_masked_proposals(
            clean_input_ids=clean_input_ids,
            noisy_input_ids=noisy.unsqueeze(0),
            position_ids=position_ids,
            masked_indices=masked_indices.unsqueeze(0),
            num_tokens=[num_tokens],
            sample_temperature=temperature,
            sample_top_k=top_k,
            sample_top_p=top_p,
        )
        noisy[target_block_mask] = proposal_ids_full[0, target_block_mask]

    return noisy, answer_mask, answer_block_ids, total_blocks


@torch.no_grad()
def rollout_rollback_branches(
    model,
    clean_input_ids: torch.LongTensor,
    labels: torch.LongTensor,
    position_ids: torch.LongTensor,
    full_parent_ids: torch.LongTensor,
    answer_mask: torch.BoolTensor,
    answer_block_ids: torch.LongTensor,
    rollback_blocks: list[int],
    num_tokens,
    rollout_strategy: str,
    confidence_threshold: float,
    temperature: float,
    top_k: int,
    top_p: float,
):
    branch_count = len(rollback_blocks)
    noisy = full_parent_ids.unsqueeze(0).repeat(branch_count, 1)
    for row_idx, rollback_block in enumerate(rollback_blocks):
        reroll_mask = answer_mask & answer_block_ids.ge(rollback_block)
        noisy[row_idx, reroll_mask] = model.config.mask_token_id

    terminal = model._rollout_gap_state_to_terminal(
        clean_input_ids=clean_input_ids.repeat(branch_count, 1),
        noisy_input_ids=noisy,
        labels=labels.repeat(branch_count, 1),
        position_ids=position_ids.repeat(branch_count, 1),
        num_tokens=[num_tokens] * branch_count,
        start_stage=0,
        rollout_strategy=rollout_strategy,
        rollout_confidence_threshold=confidence_threshold,
        sample_temperature=temperature,
        sample_top_k=top_k,
        sample_top_p=top_p,
    )
    target_scope = labels.ne(-100).repeat(branch_count, 1)
    rewards = model._compute_gap_terminal_answer_rewards(
        clean_input_ids=clean_input_ids.repeat(branch_count, 1),
        terminal_input_ids=terminal,
        target_scope_mask=target_scope,
    ).to(torch.float32)
    return terminal, rewards


def decode_answer(model, token_ids: torch.Tensor, answer_mask: torch.Tensor) -> str:
    return model._decode_gap_response_tokens(token_ids[answer_mask]) or ""


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "full_remask_intervention_probe.jsonl"
    tsv_path = output_dir / "full_remask_intervention_probe.tsv"

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch_dtype(args.dtype),
    ).to(device)
    # SDAR's block-diffusion helper passes a flex-attention BlockMask. In this
    # model implementation the flex path is under `self.training`; keep no_grad
    # for diagnostics but use train mode so BlockMask is handled correctly.
    model.train()
    model._gap_reward_tokenizer = tokenizer
    model._grpo_tokenizer = tokenizer
    model.config.gap_rollout_steps = int(args.rollout_steps)
    model.config.gap_rollout_strategy = args.rollout_strategy
    model.config.gap_rollout_confidence_threshold = float(args.confidence_threshold)
    model.config.gap_rollout_scope = "all"
    model.config.gap_grpo_initial_rollout_temperature = float(args.temperature)
    model.config.gap_grpo_rollout_temperature = float(args.temperature)
    model.config.gap_grpo_rollout_top_k = int(args.top_k)
    model.config.gap_grpo_rollout_top_p = float(args.top_p)
    if args.block_size is not None:
        model.config.block_size = int(args.block_size)

    rows = load_jsonl(Path(args.data), args.start_index, args.num_examples)
    summary_rows = []

    with jsonl_path.open("w") as jf:
        for local_idx, row in enumerate(rows):
            example_idx = args.start_index + local_idx
            encoded = encode_example(tokenizer, row["question"], row["answer"], args.max_seq_len, device)
            if encoded is None:
                record = {"example_index": example_idx, "skipped": True, "reason": "over_max_seq_len"}
                jf.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            clean_input_ids, labels, position_ids, _ = encoded
            num_tokens = torch.tensor([clean_input_ids.shape[1]], dtype=torch.long, device=device)
            full_parent_ids, answer_mask, answer_block_ids, total_blocks = build_full_parent_rollout(
                model=model,
                clean_input_ids=clean_input_ids,
                labels=labels,
                position_ids=position_ids,
                num_tokens=num_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )

            baseline_reward = model._compute_gap_terminal_answer_rewards(
                clean_input_ids=clean_input_ids,
                terminal_input_ids=full_parent_ids.unsqueeze(0),
                target_scope_mask=labels.ne(-100),
            )[0].float()
            baseline_text = decode_answer(model, full_parent_ids, answer_mask)
            target_text = decode_answer(model, clean_input_ids[0], answer_mask)

            block_limit = min(int(total_blocks), int(args.max_blocks))
            branches = []
            for start in range(0, block_limit, args.branch_batch_size):
                rollback_blocks = list(range(start, min(block_limit, start + args.branch_batch_size)))
                terminal, rewards = rollout_rollback_branches(
                    model=model,
                    clean_input_ids=clean_input_ids,
                    labels=labels,
                    position_ids=position_ids,
                    full_parent_ids=full_parent_ids,
                    answer_mask=answer_mask,
                    answer_block_ids=answer_block_ids,
                    rollback_blocks=rollback_blocks,
                    num_tokens=num_tokens,
                    rollout_strategy=args.rollout_strategy,
                    confidence_threshold=args.confidence_threshold,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                for row_idx, rollback_block in enumerate(rollback_blocks):
                    reward = float(rewards[row_idx].item())
                    branch = {
                        "rollback_block": rollback_block,
                        "reward": reward,
                        "delta": reward - float(baseline_reward.item()),
                        "correct": bool(reward > 0.5),
                    }
                    if args.include_text:
                        branch["text"] = decode_answer(model, terminal[row_idx], answer_mask)
                    branches.append(branch)

            best_branch = max(branches, key=lambda item: item["delta"]) if branches else None
            win_count = sum(1 for item in branches if item["delta"] > 0.0)
            lose_count = sum(1 for item in branches if item["delta"] < 0.0)
            tie_count = len(branches) - win_count - lose_count
            record = {
                "example_index": example_idx,
                "subject": row.get("subject"),
                "level": row.get("level"),
                "source": row.get("source"),
                "total_blocks": int(total_blocks),
                "probed_blocks": block_limit,
                "baseline_reward": float(baseline_reward.item()),
                "baseline_correct": bool(float(baseline_reward.item()) > 0.5),
                "win_count": win_count,
                "lose_count": lose_count,
                "tie_count": tie_count,
                "best_delta": best_branch["delta"] if best_branch else 0.0,
                "best_block": best_branch["rollback_block"] if best_branch else None,
                "target_text": target_text,
                "baseline_text": baseline_text if args.include_text else None,
                "branches": branches,
            }
            jf.write(json.dumps(record, ensure_ascii=False) + "\n")
            jf.flush()
            summary_rows.append(record)
            print(
                f"[{example_idx}] blocks={total_blocks} probed={block_limit} "
                f"base={record['baseline_reward']:.0f} best_delta={record['best_delta']:.0f} "
                f"best_block={record['best_block']} win/lose/tie={win_count}/{lose_count}/{tie_count}",
                flush=True,
            )

    with tsv_path.open("w") as tf:
        tf.write(
            "example_index\ttotal_blocks\tprobed_blocks\tbaseline_reward\tbaseline_correct\t"
            "best_delta\tbest_block\twin_count\tlose_count\ttie_count\n"
        )
        for record in summary_rows:
            tf.write(
                f"{record['example_index']}\t{record['total_blocks']}\t{record['probed_blocks']}\t"
                f"{record['baseline_reward']}\t{int(record['baseline_correct'])}\t"
                f"{record['best_delta']}\t{record['best_block']}\t"
                f"{record['win_count']}\t{record['lose_count']}\t{record['tie_count']}\n"
            )

    if summary_rows:
        examples = len(summary_rows)
        any_win = sum(1 for row in summary_rows if row["win_count"] > 0)
        any_loss = sum(1 for row in summary_rows if row["lose_count"] > 0)
        avg_best_delta = sum(float(row["best_delta"]) for row in summary_rows) / examples
        print(f"summary examples={examples} any_win={any_win} any_loss={any_loss} avg_best_delta={avg_best_delta:.4f}")
    print(f"wrote {jsonl_path}")
    print(f"wrote {tsv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
