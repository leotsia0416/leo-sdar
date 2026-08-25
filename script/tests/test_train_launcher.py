from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from script import train_launcher


class TrainLauncherTest(unittest.TestCase):
    def _args(self, recipe: str | None, weights: str | None = None) -> argparse.Namespace:
        return argparse.Namespace(recipe=recipe, weights=weights, overrides=[], validate_only=True)

    def test_missing_recipe_defaults_to_shared_advantage(self):
        with patch.dict(os.environ, {}, clear=True):
            config, _, recipe, _ = train_launcher._load_effective_config(self._args(None))

        self.assertEqual(recipe, "shared_advantage")
        self.assertEqual(config["gap_grpo_advantage_mode"], "shared")

    def test_removed_research_recipes_are_not_public_routes(self):
        for recipe in ("joint_vgr", "value_only"):
            with self.subTest(recipe=recipe):
                with patch.dict(os.environ, {}, clear=True):
                    with self.assertRaisesRegex(ValueError, "Unknown training recipe"):
                        train_launcher._load_effective_config(self._args(recipe))

    def test_shared_recipe_uses_canonical_code_and_model_only_checkpoints(self):
        with patch.dict(os.environ, {}, clear=True):
            config, _, recipe, _ = train_launcher._load_effective_config(self._args("shared_advantage"))

        self.assertEqual(recipe, "shared_advantage")
        self.assertEqual(config["gap_grpo_advantage_mode"], "shared")
        self.assertFalse(config["gap_grpo_use_baseline_branch"])
        self.assertEqual(Path(config["model_code_path"]), train_launcher.CANONICAL_MODEL_CODE.resolve())
        self.assertTrue(config["save_only_model"])
        self.assertIsNone(config["resume_from_checkpoint"])
        self.assertLessEqual(config["save_total_limit"], 2)

    def test_separate_recipe_enables_keep_baseline(self):
        with patch.dict(os.environ, {}, clear=True):
            config, _, recipe, _ = train_launcher._load_effective_config(self._args("separate_advantage"))

        self.assertEqual(recipe, "separate_advantage")
        self.assertEqual(config["gap_grpo_advantage_mode"], "separate")
        self.assertTrue(config["gap_grpo_use_baseline_branch"])

    def test_checkpoint_is_weights_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint-1"
            checkpoint.mkdir()
            (checkpoint / "model.safetensors").touch()

            with patch.dict(os.environ, {}, clear=True):
                config, _, _, _ = train_launcher._load_effective_config(
                    self._args("shared_advantage", str(checkpoint))
                )

            self.assertEqual(Path(config["model_name_or_path"]), checkpoint.resolve())
            self.assertEqual(Path(config["model_code_path"]), train_launcher.CANONICAL_MODEL_CODE.resolve())

    def test_legacy_checkpoint_path_is_rejected(self):
        with patch.dict(os.environ, {"TRAIN_CHECKPOINT_PATH": "checkpoint/old"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TRAIN_CHECKPOINT_PATH is disabled"):
                train_launcher._load_effective_config(self._args("shared_advantage"))

    def test_full_training_state_resume_is_rejected(self):
        with patch.dict(
            os.environ,
            {"TRAIN_RESUME_FROM_CHECKPOINT": "checkpoint/old/checkpoint-1"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "Full optimizer/scheduler resume is disabled"):
                train_launcher._load_effective_config(self._args("shared_advantage"))

    def test_route_yaml_inherits_common_training_parameters(self):
        loaded = train_launcher._load_yaml_config(
            train_launcher.SCRIPT_DIR / "config" / "separate_advantage.yaml"
        )

        self.assertEqual(loaded["route"], "separate_advantage")
        self.assertEqual(loaded["dataset"], "competition_math_train_7500")
        self.assertEqual(loaded["gap_grpo_advantage_mode"], "separate")
        self.assertTrue(loaded["gap_grpo_use_baseline_branch"])

    def test_yaml_route_is_used_when_config_path_is_passed_directly(self):
        path = train_launcher.SCRIPT_DIR / "config" / "shared_advantage.yaml"
        with patch.dict(os.environ, {}, clear=True):
            config, _, recipe, _ = train_launcher._load_effective_config(self._args(str(path)))

        self.assertEqual(recipe, "shared_advantage")
        self.assertEqual(config["gap_grpo_advantage_mode"], "shared")


if __name__ == "__main__":
    unittest.main()
