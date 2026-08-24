#!/usr/bin/env python3
"""Fail fast when the installed SDAR training environment is incompatible."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys

import flash_attn
import torch
import transformers


EXPECTED = {
    "python": (3, 11),
    "torch": "2.8.0+cu128",
    "transformers": "4.52.4",
    "flash-attn": "2.8.3",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    actual = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "flash-attn": importlib.metadata.version("flash-attn"),
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cxx11_abi": torch._C._GLIBCXX_USE_CXX11_ABI,
    }

    if sys.version_info[:2] != EXPECTED["python"]:
        raise RuntimeError(f"Expected Python 3.11, got {actual['python']}")
    for package in ("torch", "transformers", "flash-attn"):
        if actual[package] != EXPECTED[package]:
            raise RuntimeError(f"Expected {package} {EXPECTED[package]}, got {actual[package]}")
    if actual["torch_cuda_runtime"] != "12.8":
        raise RuntimeError(f"Expected the PyTorch CUDA 12.8 runtime, got {actual['torch_cuda_runtime']}")
    if not actual["cxx11_abi"]:
        raise RuntimeError("The pinned FlashAttention wheel requires PyTorch CXX11 ABI=True")
    if args.require_gpu and not actual["cuda_available"]:
        raise RuntimeError("PyTorch cannot access an NVIDIA GPU")

    if actual["cuda_available"]:
        actual["gpu"] = torch.cuda.get_device_name(0)
        actual["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    else:
        actual["gpu"] = "not visible on this node; deferred until the Slurm job"
    for key, value in actual.items():
        print(f"{key}: {value}")
    print("SDAR environment verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
