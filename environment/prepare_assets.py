#!/usr/bin/env python3
"""Download immutable model/data assets omitted from Git on a fresh clone."""

from __future__ import annotations

import json
import os
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download


REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "training" / "model" / "SDAR-1.7B-Chat"
DRPO_CHECKPOINT_DIR = (
    REPO_ROOT / "checkpoint" / "grpo_from_remask_head_ref_only_90861" / "checkpoint-450"
)
DATA_DIR = REPO_ROOT / "training" / "local_data"
DATA_FILE = DATA_DIR / "competition_math_train_7500.jsonl"
DATA_INFO = DATA_DIR / "dataset_info.json"
EVAL_DATA_DIR = REPO_ROOT / "evaluation" / "local_data"

MODEL_REPO = "JetLM/SDAR-1.7B-Chat"
MODEL_REVISION = "14fcc4b796f05b9a11aa565b2353199af757d079"
DRPO_REPO = "NYCU-MLLab/Diffusion-Learning-via-Strategic-Denoising-and-Remasking"
DRPO_REVISION = "a061aa70bc832f89ad976a5ae905b35ff3f5ee31"
DATA_REPO = "EleutherAI/hendrycks_math"
DATA_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
GSM8K_REPO = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH_CONFIGS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
MODEL_ASSETS = (
    "model.safetensors",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
)
DRPO_ASSETS = (
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
)


def _line_count(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def prepare_model_assets() -> None:
    missing = [name for name in MODEL_ASSETS if not (MODEL_DIR / name).is_file()]
    if missing:
        print(f"Downloading missing model assets from {MODEL_REPO}: {', '.join(missing)}")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=MODEL_REPO,
            revision=MODEL_REVISION,
            local_dir=MODEL_DIR,
            allow_patterns=[
                "*.safetensors",
                "*.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.json",
                "merges.txt",
                "added_tokens.json",
                "special_tokens_map.json",
                "generation_config.json",
                "chat_template.jinja",
            ],
        )
    still_missing = [name for name in MODEL_ASSETS if not (MODEL_DIR / name).is_file()]
    if still_missing:
        raise RuntimeError(f"Model assets are still missing: {', '.join(still_missing)}")
    print(f"Model assets ready: {MODEL_DIR}")


def prepare_drpo_checkpoint() -> None:
    """Download only final DRPO tensors; executable code stays in the repo."""
    missing = [name for name in DRPO_ASSETS if not (DRPO_CHECKPOINT_DIR / name).is_file()]
    if missing:
        print(f"Downloading tensor-only DRPO checkpoint from {DRPO_REPO}: {', '.join(missing)}")
        DRPO_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=DRPO_REPO,
            revision=DRPO_REVISION,
            local_dir=DRPO_CHECKPOINT_DIR,
            allow_patterns=list(DRPO_ASSETS),
        )
    still_missing = [name for name in DRPO_ASSETS if not (DRPO_CHECKPOINT_DIR / name).is_file()]
    if still_missing:
        raise RuntimeError(f"DRPO checkpoint tensors are still missing: {', '.join(still_missing)}")
    print(f"DRPO checkpoint ready: {DRPO_CHECKPOINT_DIR}")


def _write_dataset_info() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    info = {
        "competition_math_train_7500": {
            "file_name": DATA_FILE.name,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        }
    }
    DATA_INFO.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def prepare_training_data() -> None:
    if DATA_FILE.is_file():
        count = _line_count(DATA_FILE)
        if count != 7500:
            raise RuntimeError(f"Expected 7500 rows in {DATA_FILE}, found {count}; refusing to overwrite it")
    else:
        print(f"Building 7500-row training set from {DATA_REPO}")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        temporary = DATA_FILE.with_suffix(".jsonl.incomplete")
        count = 0
        with temporary.open("w", encoding="utf-8") as handle:
            for config_name in MATH_CONFIGS:
                dataset = load_dataset(
                    DATA_REPO,
                    config_name,
                    split="train",
                    revision=DATA_REVISION,
                )
                for example in dataset:
                    row = {
                        "instruction": example["problem"],
                        "input": "",
                        "output": example["solution"],
                        "system": "",
                        "type": example["type"],
                        "level": example["level"],
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        if count != 7500:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Expected 7500 downloaded rows, got {count}")
        os.replace(temporary, DATA_FILE)

    if not DATA_INFO.is_file():
        _write_dataset_info()
    print(f"Training data ready: {DATA_FILE} (7500 rows)")


def _write_jsonl_dataset(path: Path, records, expected_count: int) -> None:
    if path.is_file():
        count = _line_count(path)
        if count != expected_count:
            raise RuntimeError(f"Expected {expected_count} rows in {path}, found {count}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
            count += 1
    if count != expected_count:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Expected {expected_count} downloaded rows for {path}, got {count}")
    os.replace(temporary, path)


def prepare_evaluation_data() -> None:
    gsm8k_root = EVAL_DATA_DIR / "gsm8k"
    for split, expected_count in (("train", 7473), ("test", 1319)):
        path = gsm8k_root / f"{split}.jsonl"
        if not path.is_file():
            print(f"Building GSM8K {split} split from {GSM8K_REPO}")
            records = load_dataset(
                GSM8K_REPO,
                "main",
                split=split,
                revision=GSM8K_REVISION,
            )
        else:
            records = ()
        _write_jsonl_dataset(path, records, expected_count)

    math500_path = EVAL_DATA_DIR / "math500" / "test.jsonl"
    if not math500_path.is_file():
        print(f"Building MATH-500 test split from {MATH500_REPO}")
        math500_records = load_dataset(
            MATH500_REPO,
            split="test",
            revision=MATH500_REVISION,
        )
    else:
        math500_records = ()
    _write_jsonl_dataset(math500_path, math500_records, 500)
    print(f"Evaluation data ready: {EVAL_DATA_DIR}")


def main() -> int:
    prepare_model_assets()
    prepare_drpo_checkpoint()
    prepare_training_data()
    prepare_evaluation_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
