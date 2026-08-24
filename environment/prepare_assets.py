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
DATA_DIR = REPO_ROOT / "training" / "local_data"
DATA_FILE = DATA_DIR / "competition_math_train_7500.jsonl"
DATA_INFO = DATA_DIR / "dataset_info.json"

MODEL_REPO = "JetLM/SDAR-1.7B-Chat"
MODEL_REVISION = "14fcc4b796f05b9a11aa565b2353199af757d079"
DATA_REPO = "EleutherAI/hendrycks_math"
DATA_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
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


def main() -> int:
    prepare_model_assets()
    prepare_training_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
