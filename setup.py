#!/usr/bin/env python3
"""Bootstrap the complete SDAR training/evaluation environment."""

from __future__ import print_function

import os
from pathlib import Path
import platform
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent
BOOTSTRAP_ENV = REPO_ROOT / ".bootstrap-uv"
TRAIN_ENV = REPO_ROOT / ".venv-sdar"
UV_VERSION = "0.11.18"
PYTHON_VERSION = "3.11.15"


def run(command):
    print("\n+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=str(REPO_ROOT), check=True)


def bootstrap_uv():
    bootstrap_python = BOOTSTRAP_ENV / "bin" / "python"
    uv_bin = BOOTSTRAP_ENV / "bin" / "uv"

    if not bootstrap_python.is_file():
        run([sys.executable, "-m", "venv", str(BOOTSTRAP_ENV)])

    expected = "uv {}".format(UV_VERSION)
    installed = ""
    if uv_bin.is_file():
        result = subprocess.run(
            [str(uv_bin), "--version"],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        installed = result.stdout.strip()

    if not installed.startswith(expected):
        run(
            [
                str(bootstrap_python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "--progress-bar",
                "off",
                "uv=={}".format(UV_VERSION),
            ]
        )
    return uv_bin


def create_training_environment(uv_bin):
    if TRAIN_ENV.exists() and not (TRAIN_ENV / "pyvenv.cfg").is_file():
        raise RuntimeError("Refusing to overwrite a non-virtual-environment path: {}".format(TRAIN_ENV))

    if not (TRAIN_ENV / "pyvenv.cfg").is_file():
        run(
            [
                uv_bin,
                "venv",
                TRAIN_ENV,
                "--python",
                PYTHON_VERSION,
                "--managed-python",
            ]
        )

    env_python = TRAIN_ENV / "bin" / "python"
    run(
        [
            uv_bin,
            "pip",
            "sync",
            "--python",
            env_python,
            REPO_ROOT / "environment" / "requirements.lock",
            "--torch-backend",
            "cu128",
            "--link-mode",
            "copy",
            "--strict",
        ]
    )
    return env_python


def validate_repository(env_python):
    run([env_python, REPO_ROOT / "environment" / "verify.py"])
    run([env_python, REPO_ROOT / "environment" / "prepare_assets.py"])
    for route in ("shared_advantage", "separate_advantage", "legacy"):
        run([env_python, REPO_ROOT / "script" / "train_launcher.py", route, "--validate-only"])
    for route in ("remask", "base", "math500"):
        run([env_python, REPO_ROOT / "script" / "eval_launcher.py", route, "--validate-only"])
    run(
        [
            env_python,
            "-m",
            "pytest",
            "-q",
            REPO_ROOT / "script" / "tests" / "test_shell_entrypoints.py",
            REPO_ROOT / "script" / "tests" / "test_train_launcher.py",
            REPO_ROOT / "script" / "tests" / "test_eval_launcher.py",
            REPO_ROOT / "training" / "tests" / "test_gap_vgr.py",
            REPO_ROOT / "training" / "tests" / "test_weights_only_checkpoint.py",
            REPO_ROOT / "evaluation" / "tests" / "test_hf_evaluate.py",
        ]
    )


def main():
    if os.name != "posix" or sys.platform != "linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("The locked CUDA/FlashAttention environment currently targets Linux x86-64")
    if sys.version_info < (3, 9):
        raise RuntimeError("Bootstrap Python 3.9 or newer is required")

    print("SDAR one-command environment setup")
    print("Repository:", REPO_ROOT)
    (REPO_ROOT / "logs").mkdir(parents=True, exist_ok=True)
    uv_bin = bootstrap_uv()
    env_python = create_training_environment(uv_bin)
    validate_repository(env_python)

    print("\nSDAR setup completed successfully.")
    print("Training environment: {}".format(TRAIN_ENV))
    print("Submit from any directory, for example:")
    prefix = 'sbatch --chdir="{}"'.format(REPO_ROOT)
    print('  {} "{}" shared_advantage'.format(prefix, REPO_ROOT / "script" / "training.sh"))
    print('  {} "{}" separate_advantage'.format(prefix, REPO_ROOT / "script" / "training.sh"))
    print('  {} "{}" legacy'.format(prefix, REPO_ROOT / "script" / "training.sh"))
    print('  {} "{}" base'.format(prefix, REPO_ROOT / "script" / "test_gap.sh"))
    print(
        '  {} "{}" remask --weights checkpoint/RUN/checkpoint-N'.format(
            prefix, REPO_ROOT / "script" / "test_gap.sh"
        )
    )
    print('  {} "{}"'.format(prefix, REPO_ROOT / "script" / "test_gap.sh"))
    print('    # defaults to math500 with the checkpoint downloaded by setup')
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print("\nSDAR setup failed: {}".format(exc), file=sys.stderr)
        raise SystemExit(1)
