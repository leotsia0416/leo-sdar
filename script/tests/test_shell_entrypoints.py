from __future__ import annotations

import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]


class ShellEntrypointTest(unittest.TestCase):
    def _run_from_wrong_directory(
        self,
        shell_name: str,
        launcher_name: str,
        *,
        under_slurm: bool,
    ) -> tuple[subprocess.CompletedProcess[str], Path]:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "repo"
        script_dir = root / "script"
        python = root / ".venv-sdar" / "bin" / "python"
        script_dir.mkdir(parents=True)
        python.parent.mkdir(parents=True)
        shutil.copy2(REPO_ROOT / "script" / shell_name, script_dir / shell_name)
        (script_dir / launcher_name).touch()
        python.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'cwd=%s\\n' \"$PWD\"\n"
            "printf 'launcher=%s\\n' \"$1\"\n"
            "printf 'args=%s\\n' \"${*:2}\"\n",
            encoding="utf-8",
        )
        python.chmod(python.stat().st_mode | stat.S_IXUSR)

        wrong_directory = Path(temporary.name) / "elsewhere"
        wrong_directory.mkdir()
        env = os.environ.copy()
        env.pop("SDAR_REPO_ROOT", None)
        env.pop("SLURM_JOB_ID", None)
        env.pop("SLURM_SUBMIT_DIR", None)

        if under_slurm:
            fake_bin = Path(temporary.name) / "bin"
            fake_bin.mkdir()
            scontrol = fake_bin / "scontrol"
            scontrol.write_text(
                "#!/usr/bin/env bash\n"
                f"printf '%s\\n' 'JobId=123 Command={script_dir / shell_name}'\n",
                encoding="utf-8",
            )
            scontrol.chmod(scontrol.stat().st_mode | stat.S_IXUSR)
            env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
            env["SLURM_JOB_ID"] = "123"
            env["SLURM_SUBMIT_DIR"] = str(wrong_directory)

        return (
            subprocess.run(
                ["bash", str(script_dir / shell_name), "route", "--validate-only"],
                cwd=wrong_directory,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            ),
            root,
        )

    def test_direct_entrypoints_find_their_own_repository(self):
        for shell_name, launcher_name in (
            ("training.sh", "train_launcher.py"),
            ("test_gap.sh", "eval_launcher.py"),
        ):
            with self.subTest(shell=shell_name):
                result, root = self._run_from_wrong_directory(
                    shell_name, launcher_name, under_slurm=False
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"cwd={root}", result.stdout)
                self.assertIn(f"launcher={root / 'script' / launcher_name}", result.stdout)
                self.assertIn("args=route --validate-only", result.stdout)

    def test_slurm_entrypoints_use_submitted_script_not_submit_directory(self):
        for shell_name, launcher_name in (
            ("training.sh", "train_launcher.py"),
            ("test_gap.sh", "eval_launcher.py"),
        ):
            with self.subTest(shell=shell_name):
                result, root = self._run_from_wrong_directory(
                    shell_name, launcher_name, under_slurm=True
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"cwd={root}", result.stdout)
                self.assertIn(f"launcher={root / 'script' / launcher_name}", result.stdout)
                self.assertIn("args=route --validate-only", result.stdout)


if __name__ == "__main__":
    unittest.main()
