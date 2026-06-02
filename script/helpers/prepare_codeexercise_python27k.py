#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download codefuse-ai/CodeExercise-Python-27k and convert it into "
            "alpaca-format prompt/response records for training."
        )
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output alpaca-format JSON file.",
    )
    parser.add_argument(
        "--repo-id",
        default="codefuse-ai/CodeExercise-Python-27k",
        help="Dataset repo id on Hugging Face.",
    )
    parser.add_argument(
        "--filename",
        default="CodeExercise-Python-27k.json",
        help="Dataset filename inside the repo.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional cap on exported samples. <=0 means all samples.",
    )
    return parser.parse_args()


def _iter_records(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _extract_round(rounds: list[dict], role: str) -> str:
    for round_item in rounds:
        if round_item.get("role") == role:
            return (round_item.get("content") or "").strip()
    return ""


def main() -> None:
    args = parse_args()
    source_path = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename=args.filename,
        )
    )

    samples = []
    for idx, record in enumerate(_iter_records(source_path)):
        if args.max_samples > 0 and len(samples) >= args.max_samples:
            break
        rounds = record.get("chat_rounds") or []
        prompt = _extract_round(rounds, "human")
        response = _extract_round(rounds, "bot")
        if not prompt or not response:
            continue
        samples.append(
            {
                "instruction": prompt,
                "output": response,
                "source_dataset": record.get("data_name", "CodeExercise-Py"),
                "source_id": record.get("id", idx),
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(samples)} samples to {output_path}")


if __name__ == "__main__":
    main()
