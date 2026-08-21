#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

from datasets import load_dataset


HUMANEVAL_PROMPT_TEMPLATE = (
    "Read the following function signature and docstring, and fully implement "
    "the function described. Your response should only contain the code for "
    "this function.\n{prompt}"
)

MBPP_PROMPT_TEMPLATE = (
    "You are an expert Python programmer, and here is your task:\n{text}\n"
    "Your code should pass these tests:\n\n{test_list}\n"
    " You should submit your final solution in the following format: "
    "```python\n\n```"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a code-task format-alignment dataset that matches the "
            "HumanEval and sanitized MBPP evaluation prompts."
        )
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to the output alpaca-format JSON file.",
    )
    parser.add_argument(
        "--humaneval-dataset",
        default="openai/openai_humaneval",
        help="Hugging Face dataset ID for HumanEval.",
    )
    parser.add_argument(
        "--humaneval-split",
        default="test",
        help="Split to use from the HumanEval dataset.",
    )
    parser.add_argument(
        "--mbpp-dataset",
        default="google-research-datasets/mbpp",
        help="Hugging Face dataset ID for MBPP.",
    )
    parser.add_argument(
        "--mbpp-config",
        default="sanitized",
        help="Subset/config name for MBPP.",
    )
    parser.add_argument(
        "--mbpp-split",
        default="train",
        help="Split to use from the MBPP dataset.",
    )
    parser.add_argument(
        "--max-humaneval-samples",
        type=int,
        default=0,
        help="Optional cap on HumanEval samples. <=0 means all samples.",
    )
    parser.add_argument(
        "--max-mbpp-samples",
        type=int,
        default=0,
        help="Optional cap on MBPP samples. <=0 means all samples.",
    )
    parser.add_argument(
        "--include-humaneval",
        action="store_true",
        default=False,
        help="Include HumanEval records.",
    )
    parser.add_argument(
        "--include-mbpp",
        action="store_true",
        default=False,
        help="Include sanitized MBPP records.",
    )
    return parser.parse_args()


def _should_take(index: int, max_samples: int) -> bool:
    return max_samples <= 0 or index < max_samples


def _normalize_code_block(code: str) -> str:
    code = code.rstrip()
    return f"```python\n{code}\n```"


def build_humaneval_records(dataset_name: str, split: str, max_samples: int) -> list[dict[str, str]]:
    dataset = load_dataset(dataset_name, split=split)
    records: list[dict[str, str]] = []
    for idx, sample in enumerate(dataset):
        if not _should_take(idx, max_samples):
            break
        prompt = HUMANEVAL_PROMPT_TEMPLATE.format(prompt=sample["prompt"].rstrip())
        records.append(
            {
                "instruction": prompt,
                "output": sample["canonical_solution"].rstrip() + "\n",
                "task_type": "humaneval",
                "task_id": sample["task_id"],
            }
        )
    return records


def build_mbpp_records(
    dataset_name: str,
    subset: str,
    split: str,
    max_samples: int,
) -> list[dict[str, str]]:
    dataset = load_dataset(dataset_name, subset, split=split)
    records: list[dict[str, str]] = []
    for idx, sample in enumerate(dataset):
        if not _should_take(idx, max_samples):
            break
        prompt = MBPP_PROMPT_TEMPLATE.format(
            text=sample["prompt"].rstrip(),
            test_list="\n".join(sample["test_list"]).rstrip(),
        )
        records.append(
            {
                "instruction": prompt,
                "output": _normalize_code_block(sample["code"]),
                "task_type": "mbpp_sanitized",
                "task_id": str(sample["task_id"]),
            }
        )
    return records


def main() -> None:
    args = parse_args()
    include_humaneval = args.include_humaneval
    include_mbpp = args.include_mbpp
    if not include_humaneval and not include_mbpp:
        include_humaneval = True
        include_mbpp = True

    records: list[dict[str, str]] = []
    if include_humaneval:
        records.extend(
            build_humaneval_records(
                dataset_name=args.humaneval_dataset,
                split=args.humaneval_split,
                max_samples=args.max_humaneval_samples,
            )
        )
    if include_mbpp:
        records.extend(
            build_mbpp_records(
                dataset_name=args.mbpp_dataset,
                subset=args.mbpp_config,
                split=args.mbpp_split,
                max_samples=args.max_mbpp_samples,
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    humaneval_count = sum(1 for record in records if record["task_type"] == "humaneval")
    mbpp_count = sum(1 for record in records if record["task_type"] == "mbpp_sanitized")
    print(f"Wrote {len(records)} samples to {output_path}")
    print(f"HumanEval samples: {humaneval_count}")
    print(f"MBPP samples: {mbpp_count}")


if __name__ == "__main__":
    main()
