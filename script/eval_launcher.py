#!/usr/bin/env python3
"""Canonical Hugging Face evaluation launcher for SDAR-1.7B."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CANONICAL_MODEL_CODE = REPO_ROOT / "training" / "model" / "SDAR-1.7B-Chat"
HF_WORKER = REPO_ROOT / "evaluation" / "hf_evaluate.py"

RECIPE_ALIASES = {
    "gap": "remask",
    "no_remask": "base",
    "baseline": "base",
    "math-500": "math500",
}
RECIPE_CONFIGS = {
    "remask": SCRIPT_DIR / "config" / "eval_remask.yaml",
    "base": SCRIPT_DIR / "config" / "eval_base.yaml",
    "math500": SCRIPT_DIR / "config" / "eval_math500.yaml",
}
ROUTE_INVARIANTS = {
    "remask": {"backend": "hf", "use_remask": True, "decode_backend": "gap"},
    "base": {"backend": "hf", "use_remask": False, "decode_backend": "bd3"},
    "math500": {"backend": "hf", "use_remask": True, "decode_backend": "gap"},
}
DATASET_PATHS = {
    "gsm8k": REPO_ROOT / "evaluation" / "local_data" / "gsm8k" / "test.jsonl",
    "math500": REPO_ROOT / "evaluation" / "local_data" / "math500" / "test.jsonl",
}
CORE_EVAL_FILES = (
    REPO_ROOT / "script" / "eval_launcher.py",
    REPO_ROOT / "evaluation" / "hf_evaluate.py",
    REPO_ROOT / "evaluation" / "scoring.py",
    REPO_ROOT / "evaluation" / "sdar" / "decoding_bd3.py",
    REPO_ROOT / "evaluation" / "sdar" / "decoding_gap.py",
)


def _parse_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _resolve_path(raw: str | Path, *, base: Path = REPO_ROOT) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in stack:
        raise ValueError("Cyclic evaluation YAML inheritance: " + " -> ".join(map(str, (*stack, path))))
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation config does not exist: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Evaluation config must contain a YAML mapping: {path}")
    parents = loaded.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list):
        raise ValueError(f"extends must be a path or list of paths: {path}")
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = _deep_merge(merged, _load_yaml(_resolve_path(parent, base=path.parent), (*stack, path)))
    return _deep_merge(merged, loaded)


def _expand(value: Any, job_id: str) -> Any:
    if isinstance(value, str):
        return value.replace("${REPO_ROOT}", str(REPO_ROOT)).replace("%j", job_id)
    if isinstance(value, list):
        return [_expand(item, job_id) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item, job_id) for key, item in value.items()}
    return value


def _has_weights(path: Path) -> bool:
    fixed = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    return any((path / name).is_file() for name in fixed) or any(path.glob("model-*.safetensors"))


def _has_weight_prefix(path: Path, prefix: str) -> bool:
    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        return any(str(name).startswith(prefix) for name in index.get("weight_map", {}))

    from safetensors import safe_open

    for tensor_path in path.glob("*.safetensors"):
        with safe_open(tensor_path, framework="pt", device="cpu") as handle:
            if any(name.startswith(prefix) for name in handle.keys()):
                return True
    return False


def _apply_overrides(config: dict[str, Any], values: list[str]) -> None:
    for value in values:
        if "=" not in value:
            raise ValueError(f"--set expects KEY=VALUE, got: {value}")
        key, raw = value.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set has an empty key: {value}")
        config[key] = _parse_value(raw)


def _load_effective_config(args: argparse.Namespace) -> tuple[dict[str, Any], str, Path]:
    requested = RECIPE_ALIASES.get(args.recipe, args.recipe)
    if requested.endswith((".yaml", ".yml")):
        source = _resolve_path(requested)
        route = "custom"
    else:
        if requested not in RECIPE_CONFIGS:
            raise ValueError(f"Unknown evaluation route {requested!r}; choose: {', '.join(RECIPE_CONFIGS)}")
        source = RECIPE_CONFIGS[requested]
        route = requested
    config = _load_yaml(source)
    declared = RECIPE_ALIASES.get(str(config.get("route", route)), str(config.get("route", route)))
    if route == "custom":
        route = declared
    elif declared != route:
        raise ValueError(f"Route {route!r} points to YAML declaring {declared!r}: {source}")

    _apply_overrides(config, args.overrides)
    if args.weights:
        config["model_weights_path"] = args.weights
    job_id = os.getenv("SLURM_JOB_ID", "local")
    config = _expand(config, job_id)

    for key, expected in ROUTE_INVARIANTS.get(route, {}).items():
        if config.get(key) != expected:
            raise ValueError(f"Evaluation route {route!r} requires {key}={expected!r}")
    if config.get("backend") != "hf":
        raise ValueError("The canonical evaluator supports Hugging Face only; LMDeploy is disabled")

    code_path = CANONICAL_MODEL_CODE.resolve()
    weights_path = _resolve_path(config["model_weights_path"])
    if not all((code_path / name).is_file() for name in ("config.json", "modeling_sdar.py", "tokenizer.json")):
        raise FileNotFoundError(f"Canonical SDAR model code/tokenizer is incomplete: {code_path}")
    if not weights_path.is_dir() or not _has_weights(weights_path):
        raise FileNotFoundError(f"No model weights found in: {weights_path}")
    has_gap_head = _has_weight_prefix(weights_path, "gap_remask_head.")
    if route == "remask" and str(config.get("remask_policy")) == "gap_head" and not has_gap_head:
        if not args.validate_only:
            raise ValueError(
                "The remask route with remask_policy=gap_head requires a trained checkpoint; "
                "pass --weights checkpoint/RUN/checkpoint-N or set model_weights_path in YAML"
            )
        config["validation_warning"] = (
            "A trained checkpoint containing gap_remask_head tensors is required for an actual remask run"
        )
    checkpoint_root = (REPO_ROOT / "checkpoint").resolve()
    try:
        code_path.relative_to(checkpoint_root)
    except ValueError:
        pass
    else:
        raise ValueError(f"Refusing to execute model code from checkpoint storage: {code_path}")

    dataset = str(config["dataset"]).lower()
    if dataset not in DATASET_PATHS:
        raise ValueError(f"Unsupported dataset {dataset!r}; choose: {', '.join(DATASET_PATHS)}")
    dataset_path = _resolve_path(config.get("dataset_path") or DATASET_PATHS[dataset])
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Prepared evaluation dataset is missing: {dataset_path}; run python3 setup.py")

    for integer_key in ("num_gpus", "batch_size", "block_length", "max_new_tokens"):
        if int(config[integer_key]) < 1:
            raise ValueError(f"{integer_key} must be positive")
    if config.get("max_samples") is not None and int(config["max_samples"]) < 1:
        raise ValueError("max_samples must be null or a positive integer")
    if config.get("shard_strategy") not in {"strided", "contiguous"}:
        raise ValueError("shard_strategy must be 'strided' or 'contiguous'")

    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(config["run_name"])).strip("_")
    run_root = _resolve_path(config.pop("run_root"))
    output_dir = _resolve_path(args.output) if args.output else run_root / f"{run_name}_{job_id}"
    config.update(
        {
            "route": route,
            "dataset": dataset,
            "dataset_path": str(dataset_path),
            "model_code_path": str(code_path),
            "model_weights_path": str(weights_path),
            "output_dir": str(output_dir),
        }
    )
    return config, route, source


def _git_output(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_run_record(config: dict[str, Any], route: str, source: Path) -> Path:
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "effective_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    manifest = {
        "route": route,
        "backend": "hf",
        "source_config": str(source),
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_dirty": bool(_git_output("status", "--short")),
        "model_code_path": config["model_code_path"],
        "model_weights_path": config["model_weights_path"],
        "code_sha256": {str(path.relative_to(REPO_ROOT)): _sha256(path) for path in CORE_EVAL_FILES},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return output_dir / "effective_config.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate SDAR through the canonical Hugging Face path")
    parser.add_argument(
        "recipe", nargs="?", default="math500",
        help="remask, base, math500 (default), or a YAML path",
    )
    parser.add_argument("--weights", help="Tensor checkpoint directory; executable code always comes from the repo")
    parser.add_argument("--output", help="Explicit output directory")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    config, route, source = _load_effective_config(args)
    print(f"Evaluation route: {route}")
    print("Backend: Hugging Face")
    print(f"Dataset: {config['dataset']} ({config['dataset_path']})")
    print(f"Canonical code: {config['model_code_path']}")
    print(f"Weights: {config['model_weights_path']}")
    print(f"Decode backend: {config['decode_backend']}")
    print(f"Remasking: {config['use_remask']}")
    print(f"Output: {config['output_dir']}")
    if config.get("validation_warning"):
        print(f"Warning: {config['validation_warning']}", file=sys.stderr)
    if args.validate_only:
        return 0

    config_path = _write_run_record(config, route, source)
    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
        raise FileNotFoundError(f"torchrun was not found next to {sys.executable}")
    command = [
        str(torchrun), "--standalone", "--nproc_per_node", str(int(config["num_gpus"])),
        str(HF_WORKER), str(config_path),
    ]
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("HF_HOME", str(REPO_ROOT / "cache" / "huggingface"))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("OMP_NUM_THREADS", str(max(1, int(os.getenv("SLURM_CPUS_PER_TASK", "8")) // int(config["num_gpus"]))))
    print("Launching:", shlex.join(command), file=sys.stderr)
    return subprocess.run(command, cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Evaluation launch failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
