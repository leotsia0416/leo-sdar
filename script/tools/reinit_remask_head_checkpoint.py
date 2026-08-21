#!/usr/bin/env python3
"""Create a model checkpoint copy with a freshly initialized gap remask head."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


REMASK_HEAD_KEYS = (
    "gap_remask_head.up_proj.weight",
    "gap_remask_head.up_proj.bias",
    "gap_remask_head.conf_proj.weight",
    "gap_remask_head.conf_proj.bias",
    "gap_remask_head.down_proj.weight",
    "gap_remask_head.down_proj.bias",
    "gap_remask_head.base_scale",
    "gap_remask_head.residual_scale",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy a HF model directory and reinitialize gap_remask_head tensors."
    )
    parser.add_argument("--source", required=True, type=Path, help="Source HF model directory.")
    parser.add_argument("--output", required=True, type=Path, help="Destination HF model directory.")
    parser.add_argument("--seed", default=42, type=int, help="Torch RNG seed for the new head.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing output directory before writing.",
    )
    return parser.parse_args()


def copy_model_files(source: Path, output: Path, *, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    skip_names = {
        "model.safetensors",
        "checkpoint-125",
        "hf",
        "runs",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "training_args.bin",
    }
    for item in source.iterdir():
        if item.name in skip_names or item.name.startswith("checkpoint-"):
            continue
        target = output / item.name
        if item.is_dir():
            shutil.copytree(item, target, symlinks=True)
        else:
            shutil.copy2(item, target)


def load_config(source: Path) -> dict:
    with (source / "config.json").open() as handle:
        return json.load(handle)


def reinit_head_tensors(tensors: dict[str, torch.Tensor], config: dict, seed: int) -> None:
    missing = [key for key in REMASK_HEAD_KEYS if key not in tensors]
    if missing:
        raise KeyError(f"Missing gap_remask_head tensors: {missing}")

    std = float(config.get("initializer_range", 0.02))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    for key in (
        "gap_remask_head.up_proj.weight",
        "gap_remask_head.conf_proj.weight",
        "gap_remask_head.down_proj.weight",
    ):
        tensor = tensors[key]
        tensors[key] = torch.empty_like(tensor).normal_(mean=0.0, std=std, generator=generator)

    for key in (
        "gap_remask_head.up_proj.bias",
        "gap_remask_head.conf_proj.bias",
        "gap_remask_head.down_proj.bias",
    ):
        tensors[key] = torch.zeros_like(tensors[key])

    tensors["gap_remask_head.base_scale"] = torch.ones_like(tensors["gap_remask_head.base_scale"])
    tensors["gap_remask_head.residual_scale"] = torch.ones_like(tensors["gap_remask_head.residual_scale"])


def write_safetensors(source: Path, output: Path, config: dict, seed: int) -> None:
    source_weights = source / "model.safetensors"
    if not source_weights.exists():
        raise FileNotFoundError(f"Only single-file safetensors checkpoints are supported: {source_weights}")

    with safe_open(source_weights, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}

    before_stats = {
        key: {
            "mean": tensors[key].float().mean().item(),
            "std": tensors[key].float().std(unbiased=False).item(),
        }
        for key in REMASK_HEAD_KEYS
    }
    reinit_head_tensors(tensors, config, seed)
    after_stats = {
        key: {
            "mean": tensors[key].float().mean().item(),
            "std": tensors[key].float().std(unbiased=False).item(),
        }
        for key in REMASK_HEAD_KEYS
    }

    save_file(tensors, output / "model.safetensors", metadata=metadata)
    with (output / "remask_head_reinit.json").open("w") as handle:
        json.dump(
            {
                "source": str(source.resolve()),
                "seed": seed,
                "initializer_range": float(config.get("initializer_range", 0.02)),
                "reset_keys": list(REMASK_HEAD_KEYS),
                "before": before_stats,
                "after": after_stats,
            },
            handle,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not (source / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in source: {source}")

    config = load_config(source)
    copy_model_files(source, output, overwrite=args.overwrite)
    write_safetensors(source, output, config, args.seed)
    print(f"Wrote reinitialized checkpoint: {output}")


if __name__ == "__main__":
    main()
