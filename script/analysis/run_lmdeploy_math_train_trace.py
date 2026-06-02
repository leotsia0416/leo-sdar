#!/usr/bin/env python
"""Run pretrained SDAR lmdeploy generation on the hard MATH training set.

The runner uses lmdeploy's normal full-generation path for correctness. For
wrong examples it writes a cumulative token-block trace reconstructed from the
final output, which is useful for inspecting where an answer started drifting
without perturbing lmdeploy generation by repeatedly restarting from prefixes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch


PROMPT_SUFFIX = (
    "Solve the problem step by step, but keep the reasoning concise. Once you "
    "know the answer, put the final answer within \\boxed{} and stop immediately. "
    "Do not provide alternative interpretations, repeated checks, or any text "
    "after the boxed answer."
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _install_opencompass_path(repo_root: Path) -> None:
    oc_root = repo_root / "evaluation" / "opencompass"
    sys.path.insert(0, str(oc_root))


def _read_jsonl(path: Path, limit: int | None, start: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx < start:
                continue
            if limit is not None and len(rows) >= limit:
                break
            rows.append(json.loads(line))
    return rows


def _json_dump_line(handle, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    handle.flush()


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


def _trim_stop_words(text: str, stop_words: list[str]) -> tuple[str, str | None]:
    best_idx: int | None = None
    best_stop: str | None = None
    for stop in stop_words:
        if not stop:
            continue
        idx = text.find(stop)
        if idx >= 0 and (best_idx is None or idx < best_idx):
            best_idx = idx
            best_stop = stop
    if best_idx is None:
        return text, None
    return text[:best_idx], best_stop


def _format_question(raw_question: str) -> str:
    if PROMPT_SUFFIX in raw_question:
        return raw_question
    return f"{raw_question}\n{PROMPT_SUFFIX}"


def _build_chat_prompts(model, questions: list[str]) -> list[str]:
    from opencompass.models.huggingface_above_v4_33 import _convert_chat_messages

    messages = _convert_chat_messages(questions)
    prompts = [
        model.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
        for m in messages
    ]
    if model.tokenizer.bos_token:
        bos_token = model.tokenizer.bos_token
        prompts = [
            prompt.removeprefix(bos_token) if prompt.startswith(bos_token) else prompt
            for prompt in prompts
        ]
    return prompts


def _retokenize_generated_ids(model, prompt: str, generated_text: str) -> torch.LongTensor:
    prompt_ids = model.tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0]
    full_ids = model.tokenizer(
        prompt + generated_text,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0]
    return full_ids[len(prompt_ids) :]


def _decode_ids(model, generated_ids: torch.LongTensor) -> str:
    return model.tokenizer.decode(generated_ids, skip_special_tokens=False)


def _extract_gold_answer(answer_text: str) -> str:
    from opencompass.datasets.math import extract_boxed_answer, math_postprocess_sdar

    boxed = extract_boxed_answer(answer_text, strip_double_curly_brace=True)
    if boxed:
        return math_postprocess_sdar(f"\\boxed{{{boxed}}}")
    return math_postprocess_sdar(answer_text)


def _extract_pred_answer(output_text: str) -> str:
    from opencompass.datasets.math import math_postprocess_sdar

    return math_postprocess_sdar(output_text)


def _is_correct(pred_answer: str, gold_answer: str) -> bool:
    from opencompass.datasets.math import MATHEvaluator

    return bool(MATHEvaluator(version="v2").is_equiv(pred_answer, gold_answer))


def _make_model(args):
    from opencompass.models.lmdeploy_with_tf_above_v4_33 import LMDeploywithChatTemplate

    dllm_unmasking_strategy = (
        "low_confidence_dynamic"
        if args.confidence_threshold < 1.0
        else "low_confidence_static"
    )
    generation_kwargs = dict(
        top_p=args.top_p,
        top_k=args.top_k,
        temperature=args.temperature,
        do_sample=args.do_sample,
        max_new_tokens=args.max_new_tokens,
    )
    if args.random_seed is not None:
        generation_kwargs["random_seed"] = args.random_seed

    return LMDeploywithChatTemplate(
        path=str(args.model_path),
        model_kwargs=dict(
            tp=args.tp,
            dtype=args.dtype,
            max_prefill_token_num=args.max_prefill_token_num,
            cache_max_entry_count=args.cache_max_entry_count,
            dllm_block_length=args.block_length,
            dllm_denoising_steps=args.block_length,
            dllm_confidence_threshold=args.confidence_threshold,
            dllm_unmasking_strategy=dllm_unmasking_strategy,
        ),
        generation_kwargs=generation_kwargs,
    )


def _make_generation_config(model, args, chunk_len: int):
    from lmdeploy import GenerationConfig

    kwargs = dict(
        top_p=args.top_p,
        top_k=args.top_k,
        temperature=args.temperature,
        do_sample=args.do_sample,
        max_new_tokens=chunk_len,
        stop_words=list(set(model.stop_words)),
    )
    if args.random_seed is not None:
        kwargs["random_seed"] = args.random_seed
    return GenerationConfig(**kwargs)


def _write_wrong_trace(trace_dir: Path, sample_index: int, step_records: list[dict[str, Any]]) -> str:
    trace_path = trace_dir / f"sample_{sample_index:05d}.jsonl"
    with trace_path.open("w", encoding="utf-8") as f:
        for record in step_records:
            _json_dump_line(f, record)
    return str(trace_path)


def _build_output_trace(model, sample_index: int, prompt: str, output_text: str, args):
    generated_ids = _retokenize_generated_ids(model, prompt, output_text)
    records = []
    for end in range(args.block_length, int(generated_ids.numel()) + args.block_length, args.block_length):
        current_ids = generated_ids[: min(end, int(generated_ids.numel()))]
        current_text = _decode_ids(model, current_ids)
        records.append(
            dict(
                sample_index=sample_index,
                step=len(records) + 1,
                trace_kind="final_output_token_block",
                block_length=args.block_length,
                generated_tokens=int(current_ids.numel()),
                current_text=current_text,
                current_text_chars=len(current_text),
                has_complete_boxed=_has_complete_boxed(current_text),
            )
        )
    if not records:
        records.append(
            dict(
                sample_index=sample_index,
                step=1,
                trace_kind="final_output_token_block",
                block_length=args.block_length,
                generated_tokens=0,
                current_text="",
                current_text_chars=0,
                has_complete_boxed=False,
            )
        )
    return generated_ids, records


def _run_batch(model, batch: list[dict[str, Any]], args, output_handles, trace_dir: Path):
    predictions_f, wrong_f = output_handles
    questions = [_format_question(item["question"]) for item in batch]
    prompts = _build_chat_prompts(model, questions)
    outputs = model.generate(questions, max_out_len=args.max_new_tokens)

    batch_wrong = 0
    for item, prompt, output_text in zip(batch, prompts, outputs):
        generated_ids, step_records = _build_output_trace(
            model,
            item["sample_index"],
            prompt,
            output_text,
            args,
        )
        gold_answer = _extract_gold_answer(item["answer"])
        pred_answer = _extract_pred_answer(output_text)
        correct = _is_correct(pred_answer, gold_answer)
        prediction_record = dict(
            sample_index=item["sample_index"],
            correct=correct,
            pred_answer=pred_answer,
            gold_answer=gold_answer,
            stop_reason="full_generation",
            generated_tokens=int(generated_ids.numel()),
            steps=len(step_records),
            question=item["question"],
            gold_solution=item["answer"],
            output=output_text,
            subject=item.get("subject"),
            level=item.get("level"),
            source=item.get("source"),
        )
        _json_dump_line(predictions_f, prediction_record)
        if not correct:
            batch_wrong += 1
            trace_path = _write_wrong_trace(trace_dir, item["sample_index"], step_records)
            wrong_record = dict(prediction_record)
            wrong_record["trace_path"] = trace_path
            _json_dump_line(wrong_f, wrong_record)
    return len(batch), batch_wrong


def parse_args():
    repo_root = _repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=repo_root / "training/llama_factory_sdar/data/math_train_hard_boxed_prompt_local.jsonl",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=repo_root / "Models/SDAR-1.7B-Chat-",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--block-length", type=int, default=4)
    parser.add_argument("--confidence-threshold", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--max-prefill-token-num", type=int, default=4096)
    parser.add_argument("--cache-max-entry-count", type=float, default=0.6)
    parser.add_argument("--max-steps", type=int, default=4096)
    parser.add_argument("--stop-after-boxed", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = _repo_root()
    _install_opencompass_path(repo_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = args.output_dir / "wrong_step_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    examples = _read_jsonl(args.data, args.limit, args.start)
    for offset, item in enumerate(examples):
        item["sample_index"] = args.start + offset

    run_config = vars(args).copy()
    run_config["data"] = str(args.data)
    run_config["model_path"] = str(args.model_path)
    run_config["output_dir"] = str(args.output_dir)
    run_config["num_examples"] = len(examples)
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    model = _make_model(args)
    predictions_path = args.output_dir / "predictions.jsonl"
    wrong_path = args.output_dir / "wrong_outputs.jsonl"
    progress_path = args.output_dir / "progress.jsonl"
    start_time = time.time()
    total = 0
    wrong = 0

    with predictions_path.open("w", encoding="utf-8") as predictions_f, wrong_path.open("w", encoding="utf-8") as wrong_f, progress_path.open("w", encoding="utf-8") as progress_f:
        for batch_start in range(0, len(examples), args.batch_size):
            batch = examples[batch_start : batch_start + args.batch_size]
            batch_total, batch_wrong = _run_batch(
                model,
                batch,
                args,
                (predictions_f, wrong_f),
                trace_dir,
            )
            total += batch_total
            wrong += batch_wrong
            progress = dict(
                processed=total,
                wrong=wrong,
                accuracy=(total - wrong) / total if total else 0.0,
                elapsed_sec=time.time() - start_time,
            )
            _json_dump_line(progress_f, progress)
            print(json.dumps(progress, ensure_ascii=False), flush=True)

    summary = dict(
        total=total,
        correct=total - wrong,
        wrong=wrong,
        accuracy=(total - wrong) / total if total else 0.0,
        elapsed_sec=time.time() - start_time,
        predictions_path=str(predictions_path),
        wrong_outputs_path=str(wrong_path),
        wrong_step_trace_dir=str(trace_dir),
    )
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
