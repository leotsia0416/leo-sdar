#!/usr/bin/env python3
"""Canonical SDAR training launcher.

This launcher deliberately separates executable model code from model weights:

* ``model_code_path`` always points at the repository's canonical SDAR source.
* ``model_name_or_path`` is only the tokenizer/weight initialization source.
* optimizer/scheduler/RNG resume state is intentionally unsupported.

Checkpoints remain useful model snapshots, but they are never allowed to decide
which ``modeling_sdar.py`` is executed by a new training job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CANONICAL_MODEL_CODE = REPO_ROOT / "training" / "model" / "SDAR-1.7B-Chat"
LLAMAFACTORY_ROOT = REPO_ROOT / "training" / "llama_factory_sdar"

RECIPE_ALIASES = {
    "shared": "shared_advantage",
    "separate": "separate_advantage",
    "two_advantage": "separate_advantage",
    "fixed_threshold": "legacy",
    "default": "joint_vgr",
}
RECIPE_CONFIGS = {
    "shared_advantage": SCRIPT_DIR / "config" / "shared_advantage.yaml",
    "separate_advantage": SCRIPT_DIR / "config" / "separate_advantage.yaml",
    "legacy": SCRIPT_DIR / "config" / "legacy.yaml",
    "joint_vgr": SCRIPT_DIR / "config" / "training.yaml",
    "value_only": SCRIPT_DIR / "config" / "training_value_only.yaml",
}

# Operational keys are consumed here and must not reach HfArgumentParser.
LAUNCHER_KEYS = {
    "route",
    "launcher_workdir",
    "launcher_script",
    "launcher_nnodes",
    "launcher_node_rank",
    "launcher_nproc_per_node",
    "launcher_master_addr",
    "launcher_master_port",
    "run_root",
}

ROUTE_INVARIANTS = {
    "shared_advantage": {
        "gap_grpo_advantage_mode": "shared",
        "gap_grpo_use_baseline_branch": False,
    },
    "separate_advantage": {
        "gap_grpo_advantage_mode": "separate",
        "gap_grpo_use_baseline_branch": True,
    },
}

# Historical experimental keys are not accepted by the current LlamaFactory
# dataclasses. Keep this compatibility list while old YAML files are archived.
OBSOLETE_CONFIG_KEYS = {
    "gap_grpo_counterfactual_reward_mode",
    "gap_grpo_counterfactual_correctness_weight",
    "gap_grpo_counterfactual_span_cost_weight",
    "gap_grpo_counterfactual_edit_cost_weight",
    "gap_grpo_counterfactual_math_bonus",
    "gap_grpo_counterfactual_normalize_by_span",
    "gap_counterfactual_loss_weight",
    "gap_counterfactual_margin",
    "gap_counterfactual_min_abs_gain",
    "gap_remask_warmup_corruption_mode",
    "gap_remask_warmup_mask_prob",
    "gap_remask_warmup_replace_ratio",
    "gap_remask_warmup_top_k",
    "gap_remask_warmup_top_p",
    "gap_remask_warmup_temperature",
    "gap_remask_window_blocks",
    "remask_trace_credit_mode",
    "remask_trace_gamma",
}

CORE_CODE_FILES = (
    "modeling_sdar.py",
    "configuration_sdar.py",
    "gap_sdar_training.py",
    "gap_vgr.py",
    "fused_linear_diffusion_cross_entropy.py",
)


def _bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    """Merge a YAML overlay without mutating either input mapping."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_config(config_path: Path, stack: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a config and recursively apply its relative ``extends`` files."""
    config_path = config_path.resolve()
    if config_path in stack:
        chain = " -> ".join(str(path) for path in (*stack, config_path))
        raise ValueError(f"Cyclic YAML inheritance: {chain}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config does not exist: {config_path}")

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Training config must contain a YAML mapping: {config_path}")

    parents = loaded.pop("extends", [])
    if isinstance(parents, (str, Path)):
        parents = [parents]
    if not isinstance(parents, list) or not all(isinstance(item, (str, Path)) for item in parents):
        raise ValueError(f"extends must be a path or list of paths: {config_path}")

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = _resolve_path(parent, base=config_path.parent)
        merged = _deep_merge(merged, _load_yaml_config(parent_path, (*stack, config_path)))
    return _deep_merge(merged, loaded)


def _expand_job_templates(value: Any, job_id: str) -> Any:
    if isinstance(value, str):
        return value.replace("${REPO_ROOT}", str(REPO_ROOT)).replace("%j", job_id)
    if isinstance(value, list):
        return [_expand_job_templates(item, job_id) for item in value]
    if isinstance(value, dict):
        return {key: _expand_job_templates(item, job_id) for key, item in value.items()}
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_output(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _has_model_weights(model_dir: Path) -> bool:
    fixed_names = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    return any((model_dir / name).exists() for name in fixed_names) or any(model_dir.glob("model-*.safetensors"))


def _validate_model_sources(code_path: Path, weights_path: Path) -> None:
    checkpoint_root = (REPO_ROOT / "checkpoint").resolve()
    try:
        code_path.relative_to(checkpoint_root)
    except ValueError:
        pass
    else:
        raise ValueError(f"Refusing to execute model code from a checkpoint: {code_path}")

    if code_path != CANONICAL_MODEL_CODE.resolve():
        raise ValueError(
            "SDAR model_code_path must be the canonical repository source: "
            f"{CANONICAL_MODEL_CODE.resolve()} (got {code_path})"
        )
    for name in CORE_CODE_FILES:
        if not (code_path / name).is_file():
            raise FileNotFoundError(f"Canonical model code is missing {name}: {code_path}")

    if not weights_path.is_dir():
        raise FileNotFoundError(f"Model weights directory does not exist: {weights_path}")
    if not _has_model_weights(weights_path):
        raise FileNotFoundError(f"No model weights found in: {weights_path}")


def _apply_environment_overrides(config: dict[str, Any]) -> None:
    # Most current overrides map directly: gap_grpo_num_samples ->
    # TRAIN_GAP_GRPO_NUM_SAMPLES. This replaces the old 82 positional args.
    for key in list(config):
        env_name = f"TRAIN_{key.upper()}"
        if env_name in os.environ:
            config[key] = _parse_value(os.environ[env_name])

    explicit_aliases = {
        "SAVE_STEPS": "save_steps",
        "TRAIN_MODEL_PATH": "model_name_or_path",
        "TRAIN_WEIGHTS_PATH": "model_name_or_path",
        "TRAIN_RUN_NAME_BASE": "run_name",
        "TRAIN_ROLLOUT_SCOPE": "gap_rollout_scope",
    }
    for env_name, key in explicit_aliases.items():
        raw = os.getenv(env_name)
        if raw is not None and raw.strip():
            config[key] = _parse_value(raw)

    if _bool_env("TRAIN_HEAD_ONLY"):
        modules = os.getenv("HEAD_ONLY_TRAINABLE_MODULES", "gap_remask_head")
        config.update(
            {
                "finetuning_type": "freeze",
                "freeze_trainable_layers": 0,
                "freeze_trainable_modules": "all",
                "freeze_extra_modules": modules,
            }
        )


def _apply_cli_overrides(config: dict[str, Any], overrides: list[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got: {item}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--set has an empty key: {item}")
        config[key] = _parse_value(raw)


def _validate_recipe(config: dict[str, Any], recipe: str) -> None:
    for key, expected in ROUTE_INVARIANTS.get(recipe, {}).items():
        actual = config.get(key)
        if actual != expected:
            raise ValueError(
                f"Route {recipe!r} requires {key}={expected!r}, but the effective YAML has {actual!r}"
            )


def _configure_schedule_environment(recipe: str, config_name: str) -> None:
    if config_name in {"training_warmup_sft.yaml", "training_remask_head_warmup_sft.yaml"}:
        defaults = ("", "", "")
    elif recipe in {"legacy", "shared_advantage", "separate_advantage"} or config_name in {
        "training_policy_fixed_threshold.yaml",
        "training_advantage.yaml",
    }:
        defaults = ("0.00:0.50", "0.00:0.00", "0.00:0.35")
    else:
        defaults = (
            "0.00:0.30,0.30:0.50,0.70:0.65",
            "0.00:0.08,0.33:0.02,0.67:0.0",
            "0.00:0.25,0.33:0.35,0.67:0.4",
        )
    for name, value in zip(
        (
            "SDAR_GAP_REMASK_THRESHOLD_SCHEDULE",
            "SDAR_GAP_REMASK_LOSS_WEIGHT_SCHEDULE",
            "SDAR_GAP_GRPO_LOSS_WEIGHT_SCHEDULE",
        ),
        defaults,
    ):
        os.environ.setdefault(name, value)


def _load_effective_config(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], str, Path]:
    requested = args.recipe or os.getenv("TRAIN_RECIPE", "joint_vgr")
    requested = RECIPE_ALIASES.get(requested, requested)
    custom_config = os.getenv("TRAIN_CONFIG_FILE")
    if custom_config:
        config_path = _resolve_path(custom_config)
        recipe = requested if requested in RECIPE_CONFIGS else "custom"
    elif requested.endswith((".yaml", ".yml")):
        config_path = _resolve_path(requested)
        recipe = "custom"
    else:
        if requested not in RECIPE_CONFIGS:
            choices = ", ".join(sorted(RECIPE_CONFIGS))
            raise ValueError(f"Unknown training recipe {requested!r}. Choose one of: {choices}")
        config_path = RECIPE_CONFIGS[requested]
        recipe = requested

    loaded = _load_yaml_config(config_path)

    declared_route = loaded.get("route")
    if declared_route:
        declared_route = RECIPE_ALIASES.get(str(declared_route), str(declared_route))
        if recipe == "custom":
            recipe = declared_route
        elif declared_route != recipe:
            raise ValueError(
                f"Recipe {recipe!r} points to YAML declaring route {declared_route!r}: {config_path}"
            )

    launcher = {key: loaded.pop(key) for key in list(loaded) if key in LAUNCHER_KEYS}
    for key in OBSOLETE_CONFIG_KEYS:
        loaded.pop(key, None)

    profile = os.getenv("TRAIN_PROFILE", "hard_math").strip()
    if profile not in {"", "hard_math"}:
        raise ValueError(
            f"TRAIN_PROFILE={profile!r} belonged to the legacy shell launcher. "
            "Use an explicit YAML recipe and --set overrides with the canonical launcher."
        )

    _apply_environment_overrides(loaded)
    _apply_cli_overrides(loaded, args.overrides)
    job_id = os.getenv("SLURM_JOB_ID", "local")
    _validate_recipe(loaded, recipe)
    loaded = _expand_job_templates(loaded, job_id)

    if os.getenv("TRAIN_CHECKPOINT_PATH"):
        raise ValueError(
            "TRAIN_CHECKPOINT_PATH is disabled because it made checkpoints executable code sources. "
            "Use TRAIN_WEIGHTS_PATH or --weights instead."
        )
    resume_value = os.getenv("TRAIN_RESUME_FROM_CHECKPOINT") or loaded.get("resume_from_checkpoint")
    if resume_value and str(resume_value).strip().lower() not in {"none", "null"}:
        raise ValueError(
            "Full optimizer/scheduler resume is disabled. Use --weights to initialize model weights "
            "with the canonical code and a fresh optimizer."
        )

    weights_raw = args.weights or os.getenv("TRAIN_WEIGHTS_PATH") or loaded.get("model_name_or_path")
    if not weights_raw:
        weights_raw = CANONICAL_MODEL_CODE
    weights_path = _resolve_path(str(weights_raw))
    code_path = CANONICAL_MODEL_CODE.resolve()
    _validate_model_sources(code_path, weights_path)

    loaded["model_code_path"] = str(code_path)
    loaded["model_name_or_path"] = str(weights_path)
    loaded["resume_from_checkpoint"] = None
    loaded["save_only_model"] = True
    loaded["save_total_limit"] = min(int(loaded.get("save_total_limit") or 2), 2)
    _configure_schedule_environment(recipe, config_path.name)

    launcher.setdefault("launcher_workdir", str(LLAMAFACTORY_ROOT))
    launcher.setdefault("launcher_script", "./src/llamafactory/launcher.py")
    launcher.setdefault("launcher_nnodes", 1)
    launcher.setdefault("launcher_node_rank", 0)
    launcher.setdefault("launcher_nproc_per_node", 1)
    launcher.setdefault("launcher_master_addr", "127.0.0.1")
    launcher.setdefault("launcher_master_port", 6000)
    launcher.setdefault("run_root", str(REPO_ROOT / "runs" / "train"))
    launcher = _expand_job_templates(launcher, job_id)
    return loaded, launcher, recipe, config_path


def _configure_process_environment(launcher_workdir: Path) -> dict[str, str]:
    env = os.environ.copy()
    hf_home = _resolve_path(env.get("TRAIN_HF_HOME", REPO_ROOT / "Models" / "hf"))
    env["HF_HOME"] = str(hf_home)
    env["HF_MODULES_CACHE"] = str(hf_home / "modules")
    env.pop("TRANSFORMERS_CACHE", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["DISABLE_VERSION_CHECK"] = "1"
    env["SDAR_REPO_ROOT"] = str(REPO_ROOT)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    python_paths = [str(REPO_ROOT), str(launcher_workdir / "src")]
    vendor = REPO_ROOT / "vendor"
    if vendor.is_dir():
        python_paths.append(str(vendor))
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    return env


def _validate_llamafactory_config(config_path: Path, launcher_workdir: Path, env: dict[str, str]) -> dict[str, Any]:
    code = """
import json
import pathlib
import sys
import yaml
from llamafactory.hparams.parser import _parse_train_args

path = pathlib.Path(sys.argv[1])
config = yaml.safe_load(path.read_text())
model_args, _, training_args, finetuning_args, _ = _parse_train_args(config)
print(json.dumps({
    "model_code_path": model_args.model_code_path,
    "weights_path": model_args.model_name_or_path,
    "advantage_mode": model_args.gap_grpo_advantage_mode,
    "use_baseline_branch": model_args.gap_grpo_use_baseline_branch,
    "vgr_enable": model_args.gap_vgr_enable,
    "finetuning_type": finetuning_args.finetuning_type,
    "save_only_model": training_args.save_only_model,
    "resume_from_checkpoint": training_args.resume_from_checkpoint,
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(config_path)],
        cwd=launcher_workdir,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _write_run_record(
    config: dict[str, Any], launcher: dict[str, Any], recipe: str, source_config: Path
) -> Path:
    job_id = os.getenv("SLURM_JOB_ID", "local")
    run_name = str(config.get("run_name") or recipe)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("_") or recipe
    run_dir = _resolve_path(launcher["run_root"]) / f"{safe_name}_{job_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    code_hashes = {
        name: _sha256(CANONICAL_MODEL_CODE / name)
        for name in CORE_CODE_FILES
        if (CANONICAL_MODEL_CODE / name).is_file()
    }
    status = _git_output("status", "--short")
    manifest = {
        "recipe": recipe,
        "source_config": str(source_config),
        "job_id": job_id,
        "model_code_path": str(CANONICAL_MODEL_CODE.resolve()),
        "weights_path": config["model_name_or_path"],
        "resume_training_state": False,
        "save_only_model": True,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "core_code_sha256": code_hashes,
    }
    (run_dir / "effective_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    diff = _git_output(
        "diff",
        "--no-ext-diff",
        "--",
        "training/model/SDAR-1.7B-Chat",
        "training/llama_factory_sdar/src/llamafactory",
        "script",
    )
    if diff:
        (run_dir / "source.diff").write_text(diff + "\n", encoding="utf-8")
    return run_dir


def _available_port(preferred: int) -> int:
    for offset in range(32):
        candidate = preferred + offset
        if candidate > 65535:
            candidate = 10000 + offset
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
        return candidate
    raise RuntimeError(f"Could not find an available port near {preferred}")


def _parse_gpu_count(raw: str, fallback: int) -> int:
    numbers = re.findall(r"\d+", raw or "")
    return int(numbers[-1]) if numbers else fallback


def _resolve_master_addr(default: str) -> str:
    nodelist = os.getenv("SLURM_JOB_NODELIST")
    if not nodelist:
        return default
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return default
    return result.stdout.splitlines()[0].strip() if result.stdout.splitlines() else default


def _launch_training(config_path: Path, launcher: dict[str, Any], env: dict[str, str]) -> int:
    workdir = _resolve_path(launcher["launcher_workdir"])
    launcher_script = str(launcher["launcher_script"])
    torchrun = Path(sys.executable).with_name("torchrun")
    if not torchrun.is_file():
        raise FileNotFoundError(f"torchrun was not found next to the active Python: {torchrun}")

    nnodes = int(os.getenv("SLURM_JOB_NUM_NODES", launcher["launcher_nnodes"]))
    nproc = _parse_gpu_count(
        os.getenv("SLURM_GPUS_ON_NODE", ""), int(launcher["launcher_nproc_per_node"])
    )
    master_addr = os.getenv("MASTER_ADDR") or _resolve_master_addr(str(launcher["launcher_master_addr"]))
    preferred_port = int(os.getenv("MASTER_PORT", "0") or 0)
    if preferred_port <= 0:
        slurm_job = os.getenv("SLURM_JOB_ID")
        preferred_port = 10000 + (int(slurm_job) % 50000) if slurm_job and slurm_job.isdigit() else int(
            launcher["launcher_master_port"]
        )
    master_port = preferred_port if nnodes > 1 else _available_port(preferred_port)

    common = [
        str(torchrun),
        "--nnodes",
        str(nnodes),
        "--nproc_per_node",
        str(nproc),
        "--master_addr",
        master_addr,
        "--master_port",
        str(master_port),
    ]
    if nnodes > 1:
        inner_parts = [*common, "--node_rank", "${SLURM_PROCID}", launcher_script, str(config_path)]
        inner = " ".join(
            part if part == "${SLURM_PROCID}" else shlex.quote(part) for part in inner_parts
        )
        command = [
            "srun",
            "--nodes",
            str(nnodes),
            "--ntasks",
            str(nnodes),
            "--ntasks-per-node",
            "1",
            "--cpus-per-task",
            os.getenv("SLURM_CPUS_PER_TASK", "56"),
            "--export=ALL",
            "bash",
            "-lc",
            f"exec {inner}",
        ]
    else:
        node_rank = os.getenv("SLURM_NODEID", str(launcher["launcher_node_rank"]))
        command = [*common, "--node_rank", node_rank, launcher_script, str(config_path)]

    print("Launching:", shlex.join(command), file=sys.stderr)
    return subprocess.run(command, cwd=workdir, env=env).returncode


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch SDAR training with canonical code and separately selected weights."
    )
    parser.add_argument("recipe", nargs="?", help="legacy, shared_advantage, separate_advantage, joint_vgr, or YAML")
    parser.add_argument("--weights", help="Model weights directory. Its Python files are never executed.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    config, launcher, recipe, source_config = _load_effective_config(args)
    workdir = _resolve_path(launcher["launcher_workdir"])
    env = _configure_process_environment(workdir)

    temp_root = REPO_ROOT / "logs" / ".tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix="training_", dir=temp_root, delete=False, encoding="utf-8"
    ) as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
        temp_config = Path(handle.name).resolve()

    try:
        summary = _validate_llamafactory_config(temp_config, workdir, env)
        print(f"Training recipe: {recipe}", file=sys.stderr)
        print(f"Source config: {source_config}", file=sys.stderr)
        print(f"Canonical code: {summary['model_code_path']}", file=sys.stderr)
        print(f"Weights: {summary['weights_path']}", file=sys.stderr)
        displayed_mode = summary["advantage_mode"] or ("vgr" if summary["vgr_enable"] else "legacy")
        print(f"Advantage mode: {displayed_mode}", file=sys.stderr)
        print(f"KEEP baseline: {summary['use_baseline_branch']}", file=sys.stderr)
        print(f"VGR enabled: {summary['vgr_enable']}", file=sys.stderr)
        print(f"Finetuning type: {summary['finetuning_type']}", file=sys.stderr)
        print("Checkpoint state: model-only; optimizer/scheduler resume disabled", file=sys.stderr)

        if args.validate_only or _bool_env("TRAIN_VALIDATE_ONLY"):
            print(f"Validated effective config: {temp_config}")
            return 0

        run_dir = _write_run_record(config, launcher, recipe, source_config)
        print(f"Run record: {run_dir}", file=sys.stderr)
        return _launch_training(temp_config, launcher, env)
    finally:
        temp_config.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"training launcher error: {exc}", file=sys.stderr)
        raise SystemExit(2)
