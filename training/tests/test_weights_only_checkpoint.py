from pathlib import Path

import pytest

from llamafactory.train.sft.workflow import _prune_to_weights_only


def test_checkpoint_pruning_keeps_only_weight_tensors(tmp_path: Path):
    checkpoint = tmp_path / "checkpoint-25"
    checkpoint.mkdir()
    for name in (
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "modeling_sdar.py",
        "trainer_state.json",
        "training_args.bin",
        "tokenizer.json",
    ):
        (checkpoint / name).write_text(name, encoding="utf-8")
    (checkpoint / "rng_state").mkdir()
    (checkpoint / "rng_state" / "state.pt").write_text("state", encoding="utf-8")

    _prune_to_weights_only(checkpoint)

    assert sorted(path.name for path in checkpoint.iterdir()) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]


def test_checkpoint_pruning_refuses_arbitrary_directory(tmp_path: Path):
    arbitrary = tmp_path / "important-data"
    arbitrary.mkdir()

    with pytest.raises(ValueError, match="non-checkpoint"):
        _prune_to_weights_only(arbitrary)
