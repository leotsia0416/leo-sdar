#!/usr/bin/env python3
"""Distributed Hugging Face evaluator for the canonical SDAR implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch
import torch.distributed as dist
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
OPENCOMPASS_ROOT = REPO_ROOT / "evaluation" / "opencompass"
if str(OPENCOMPASS_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENCOMPASS_ROOT))

from opencompass.models import SDARGapwithChatTemplate  # noqa: E402


PROMPT_SUFFIX = (
    "\nSolve the problem step by step, but keep the reasoning concise. "
    "Once you know the answer, put the final answer within \\boxed{} and "
    "stop immediately. Do not provide alternative interpretations, repeated "
    "checks, or any text after the boxed answer."
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(record)
    return records


def _problem_and_answer(dataset: str, record: dict[str, Any]) -> tuple[str, str]:
    if dataset == "gsm8k":
        problem = str(record["question"])
        answer = str(record["answer"]).split("####")[-1].strip().replace(",", "")
        return problem, answer
    if dataset == "math500":
        return str(record["problem"]), str(record.get("answer", record.get("solution", "")))
    raise ValueError(f"Unsupported evaluation dataset: {dataset}")


def _fallback_normalize(value: str) -> str:
    value = value.strip().replace(",", "")
    value = re.sub(r"\s+", "", value)
    return value.rstrip(".")


def _score_prediction(prediction: str, answer: str) -> tuple[bool, str, str]:
    """Use the repository's pinned math verifier for GSM8K and MATH-500."""
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        gold = parse(
            f"${answer}$",
            extraction_mode="first_match",
            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
        )
        parsed = parse(
            prediction,
            extraction_mode="first_match",
            extraction_config=[
                LatexExtractionConfig(
                    normalization_config=NormalizationConfig(
                        nits=False,
                        malformed_operators=False,
                        basic_latex=True,
                        equations=True,
                        boxed="all",
                        units=True,
                    ),
                    boxed_match_priority=0,
                    try_extract_without_anchor=False,
                ),
                ExprExtractionConfig(),
            ],
        )
        if gold and parsed:
            return bool(verify(parsed, gold)), str(parsed), str(gold)
    except Exception:
        pass

    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", prediction.replace(",", ""))
    parsed_text = numbers[-1] if numbers else prediction
    return (
        _fallback_normalize(parsed_text) == _fallback_normalize(answer),
        parsed_text,
        answer,
    )


def _configure_trace_paths(config: dict[str, Any], output_dir: Path, rank: int) -> None:
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    mappings = (
        ("record_remask_trace", "SDAR_REMASK_TRACE_PATH", f"remask_rank{rank}.jsonl"),
        ("record_forward_counts", "SDAR_FORWARD_COUNT_PATH", f"forward_rank{rank}.jsonl"),
        ("record_decode_efficiency", "SDAR_DECODE_EFFICIENCY_PATH", f"decode_rank{rank}.jsonl"),
    )
    for config_key, env_name, file_name in mappings:
        if bool(config.get(config_key, False)):
            os.environ[env_name] = str(trace_dir / file_name)
        else:
            os.environ.pop(env_name, None)


def _build_model(config: dict[str, Any]) -> SDARGapwithChatTemplate:
    code_path = str(config["model_code_path"])
    weights_path = str(config["model_weights_path"])
    os.environ["SDAR_DECODE_BACKEND"] = str(config["decode_backend"])
    os.environ["SDAR_PROMPT_BUCKET_SIZE"] = str(config["prompt_bucket_size"])
    os.environ["SDAR_REMASK_POLICY"] = str(config["remask_policy"])
    os.environ["SDAR_REMASK_BUDGET_RATIO"] = str(config["remask_budget_ratio"])
    os.environ["SDAR_MAX_REMASK_STEPS_PER_EXAMPLE"] = str(
        config["max_remask_steps_per_example"]
    )

    model = SDARGapwithChatTemplate(
        path=code_path,
        weights_path=weights_path,
        tokenizer_path=code_path,
        generation_kwargs={
            "mask_id": 151669,
            "gen_length": int(config["max_new_tokens"]),
            "block_length": int(config["block_length"]),
            "denoising_steps": int(config["block_length"]),
            "temperature": float(config["temperature"]),
            "top_k": int(config["top_k"]),
            "top_p": float(config["top_p"]),
            "remasking_strategy": "low_confidence_dynamic",
            "confidence_threshold": float(config["confidence_threshold"]),
            "remask_threshold": float(config["remask_threshold"]),
            "remask_start_ratio": float(config["remask_start_ratio"]),
            "remask_interval_blocks": int(config["remask_interval_blocks"]),
            "remask_window_blocks": int(config["remask_window_blocks"]),
            "max_remask_candidates": int(config["max_remask_candidates"]),
            "remask_policy": str(config["remask_policy"]),
            "remask_budget_ratio": float(config["remask_budget_ratio"]),
            "max_remask_steps_per_example": int(config["max_remask_steps_per_example"]),
            "remask_start_tokens": int(config["remask_start_tokens"]),
            "remask_prefix_guard_tokens": int(config["remask_prefix_guard_tokens"]),
            "remask_tail_guard_blocks": int(config["remask_tail_guard_blocks"]),
        },
        model_kwargs={
            "torch_dtype": f"torch.{config['torch_dtype']}",
            "trust_remote_code": True,
            "device_map": "cuda",
        },
    )
    model.model.config.gap_enable = bool(config["use_remask"])
    return model


def _write_rank_predictions(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _aggregate(output_dir: Path, world_size: int) -> None:
    predictions = []
    for rank in range(world_size):
        predictions.extend(_read_jsonl(output_dir / "predictions" / f"rank{rank}.jsonl"))
    predictions.sort(key=lambda item: int(item["index"]))
    _write_rank_predictions(output_dir / "predictions.jsonl", predictions)
    correct = sum(bool(item["correct"]) for item in predictions)
    summary = {
        "num_examples": len(predictions),
        "num_correct": correct,
        "accuracy": 100.0 * correct / len(predictions) if predictions else 0.0,
    }
    (output_dir / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: hf_evaluate.py EFFECTIVE_CONFIG.yaml")
    config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Effective evaluation config must be a YAML mapping")

    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    _configure_trace_paths(config, output_dir, rank)

    all_records = _read_jsonl(Path(config["dataset_path"]))
    start = int(config.get("start_index", 0))
    maximum = config.get("max_samples")
    selected = all_records[start : start + int(maximum) if maximum is not None else None]
    indexed = list(enumerate(selected, start=start))
    local_records = indexed[rank::world_size]

    model = _build_model(config)
    batch_size = int(config["batch_size"])
    predictions = []
    for offset in range(0, len(local_records), batch_size):
        batch = local_records[offset : offset + batch_size]
        prepared = [_problem_and_answer(str(config["dataset"]), item) for _, item in batch]
        prompts = [problem + PROMPT_SUFFIX for problem, _ in prepared]
        outputs = model.generate(prompts, max_out_len=int(config["max_new_tokens"]))
        for (index, _), (problem, answer), prediction in zip(batch, prepared, outputs):
            correct, parsed, parsed_gold = _score_prediction(prediction, answer)
            predictions.append(
                {
                    "index": index,
                    "problem": problem,
                    "answer": answer,
                    "prediction": prediction,
                    "parsed_prediction": parsed,
                    "parsed_answer": parsed_gold,
                    "correct": correct,
                }
            )
        print(
            f"rank={rank} completed={min(offset + len(batch), len(local_records))}/{len(local_records)}",
            flush=True,
        )

    _write_rank_predictions(output_dir / "predictions" / f"rank{rank}.jsonl", predictions)
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        _aggregate(output_dir, world_size)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
