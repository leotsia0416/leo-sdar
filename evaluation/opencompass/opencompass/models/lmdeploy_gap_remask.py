import json
import os

from .lmdeploy_gap_remask_patch import (
    GAP_REMASK_STRATEGY,
    apply_gap_remask_patch,
    gap_remask_head_loaded,
    get_remask_trace,
    new_head_marker_path,
    reset_remask_trace,
)
from .lmdeploy_with_tf_above_v4_33 import LMDeploywithChatTemplate


class LMDeployGapRemaskwithChatTemplate(LMDeploywithChatTemplate):
    """Native LMDeploy SDAR wrapper with learned GAP remasking."""

    @staticmethod
    def _remask_enabled() -> bool:
        return os.getenv("SDAR_ENABLE_REMASK", "1").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    def _append_remask_trace(self, inputs, outputs, max_out_len):
        trace_path = os.getenv("SDAR_LMDEPLOY_REMASK_TRACE_PATH", "").strip()
        if not trace_path:
            return
        trace = get_remask_trace()
        marker_path = getattr(self, "_gap_remask_head_marker_path", "")
        marker_loaded = bool(marker_path and os.path.exists(marker_path))
        record = dict(
            gap_route="lmdeploy_native_gap_remask",
            remask_enabled=self._remask_enabled(),
            gap_remask_head_loaded=marker_loaded or gap_remask_head_loaded(),
            gap_remask_head_marker_path=marker_path,
            batch_size=len(inputs),
            max_out_len=max_out_len,
            repair_threshold=os.getenv("SDAR_LMDEPLOY_REPAIR_THRESHOLD", ""),
            repair_start_block=os.getenv("SDAR_LMDEPLOY_REPAIR_START_BLOCK", ""),
            max_repair_tokens=os.getenv("SDAR_LMDEPLOY_MAX_REPAIR_TOKENS", ""),
            prompt_chars=[len(str(item)) for item in inputs],
            output_chars=[len(str(item)) for item in outputs],
            **trace,
        )
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
        with open(trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _configure_gap_runtime(self, added_model_kwargs: dict):
        if not self._remask_enabled():
            return False
        marker_path = new_head_marker_path()
        self._gap_remask_head_marker_path = marker_path
        if os.path.exists(marker_path):
            os.remove(marker_path)

        block_length = int(os.getenv("SDAR_BLOCK_LENGTH", "4") or 4)
        repair_threshold = added_model_kwargs.pop(
            "repair_threshold",
            added_model_kwargs.pop("gap_remask_threshold", 0.5),
        )
        repair_start_block = added_model_kwargs.pop(
            "repair_start_block",
            added_model_kwargs.pop("gap_remask_start_block", 0),
        )
        max_repair_tokens = added_model_kwargs.pop(
            "max_repair_tokens",
            added_model_kwargs.pop("max_remask_candidates", 1),
        )
        added_model_kwargs["dllm_unmasking_strategy"] = GAP_REMASK_STRATEGY
        os.environ["SDAR_LMDEPLOY_MODEL_PATH"] = os.path.abspath(self.path)
        os.environ["SDAR_LMDEPLOY_REPAIR_THRESHOLD"] = str(repair_threshold)
        os.environ["SDAR_LMDEPLOY_REPAIR_START_BLOCK"] = str(repair_start_block)
        os.environ["SDAR_LMDEPLOY_MAX_REPAIR_TOKENS"] = str(max_repair_tokens)
        os.environ["SDAR_BLOCK_LENGTH"] = str(block_length)
        return True

    def _load_model(self, path: str, added_model_kwargs: dict = dict()):
        added_model_kwargs = added_model_kwargs.copy()
        os.environ["SDAR_LMDEPLOY_MODEL_PATH"] = os.path.abspath(path)
        self.path = path
        remask_enabled = self._configure_gap_runtime(added_model_kwargs)
        if remask_enabled:
            apply_gap_remask_patch()
        super()._load_model(path, added_model_kwargs)
        marker_loaded = bool(
            getattr(self, "_gap_remask_head_marker_path", "")
            and os.path.exists(self._gap_remask_head_marker_path)
        )
        if remask_enabled and not (marker_loaded or gap_remask_head_loaded()):
            self.logger.warning(
                "GAP remask head weights were not loaded; remask decisions may be random."
            )

    def generate(self, inputs, max_out_len, stopping_criteria=[], **kwargs):
        if not self._remask_enabled():
            return super().generate(
                inputs,
                max_out_len,
                stopping_criteria=stopping_criteria,
                **kwargs,
            )
        reset_remask_trace()
        outputs = super().generate(
            inputs,
            max_out_len,
            stopping_criteria=stopping_criteria,
            **kwargs,
        )
        self._append_remask_trace(inputs, outputs, max_out_len)
        return outputs
