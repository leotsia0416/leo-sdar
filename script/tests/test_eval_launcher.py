from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from script import eval_launcher


class EvalLauncherTest(unittest.TestCase):
    def _args(
        self,
        recipe: str,
        weights: str | None = None,
        overrides=None,
        validate_only: bool = True,
    ) -> argparse.Namespace:
        return argparse.Namespace(
            recipe=recipe,
            weights=weights,
            output=None,
            overrides=list(overrides or []),
            validate_only=validate_only,
        )

    def _load(self, args: argparse.Namespace):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = Path(temporary) / "test.jsonl"
            dataset.write_text('{"question":"1+1?","answer":"#### 2"}\n', encoding="utf-8")
            paths = dict(eval_launcher.DATASET_PATHS)
            paths["gsm8k"] = dataset
            with patch.dict(eval_launcher.DATASET_PATHS, paths, clear=True):
                return eval_launcher._load_effective_config(args)

    def test_remask_route_is_hf_gap(self):
        config, route, _ = self._load(self._args("remask"))
        self.assertEqual(route, "remask")
        self.assertEqual(config["backend"], "hf")
        self.assertEqual(config["decode_backend"], "gap")
        self.assertTrue(config["use_remask"])
        self.assertEqual(Path(config["model_code_path"]), eval_launcher.CANONICAL_MODEL_CODE.resolve())

    def test_base_route_stays_on_hugging_face(self):
        config, route, _ = self._load(self._args("base"))
        self.assertEqual(route, "base")
        self.assertEqual(config["backend"], "hf")
        self.assertEqual(config["decode_backend"], "bd3")
        self.assertFalse(config["use_remask"])

    def test_tensor_only_checkpoint_never_supplies_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint-25"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").touch()
            with patch.object(eval_launcher, "_has_weight_prefix", return_value=True):
                config, _, _ = self._load(self._args("remask", str(checkpoint)))
        self.assertEqual(Path(config["model_weights_path"]), checkpoint.resolve())
        self.assertEqual(Path(config["model_code_path"]), eval_launcher.CANONICAL_MODEL_CODE.resolve())

    def test_actual_gap_head_run_rejects_checkpoint_without_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint-25"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").touch()
            with patch.object(eval_launcher, "_has_weight_prefix", return_value=False):
                with self.assertRaisesRegex(ValueError, "requires a trained checkpoint"):
                    self._load(
                        self._args(
                            "remask",
                            str(checkpoint),
                            validate_only=False,
                        )
                    )

    def test_lmdeploy_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires backend='hf'"):
            self._load(self._args("remask", overrides=["backend=lmdeploy"]))

    def test_route_invariant_cannot_be_overridden(self):
        with self.assertRaisesRegex(ValueError, "requires decode_backend='gap'"):
            self._load(self._args("remask", overrides=["decode_backend=bd3"]))


if __name__ == "__main__":
    unittest.main()
