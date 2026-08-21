"""Runtime patches for native LMDeploy learned GAP remasking.

This route keeps LMDeploy in charge of DLLM decoding. The patch only adds the
trained GAP remask head to LMDeploy's SDAR model and changes the DLLM mask in
post-sampling when the learned policy marks visible tokens as repair targets.
"""

from collections.abc import Iterable
import json
import math
import os
import tempfile
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


GAP_REMASK_STRATEGY = "gap_remask"
_PATCHED = False
_GAP_REMASK_HEAD_LOADED = False
_LAST_GAP_REMASK_LOGITS = None
_REMASK_TRACE = {}
_REMASKED_BLOCK_KEYS = set()


class _GapRemaskHead(nn.Module):
    def __init__(self, hidden_size: int, confidence_feature_dim: int = 4, dtype=None, device=None):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype, device=device)
        self.conf_proj = nn.Linear(confidence_feature_dim, hidden_size, bias=True, dtype=dtype, device=device)
        self.down_proj = nn.Linear(hidden_size, 1, bias=True, dtype=dtype, device=device)
        self.base_scale = nn.Parameter(torch.tensor(1.0, dtype=dtype, device=device))
        self.residual_scale = nn.Parameter(torch.tensor(1.0, dtype=dtype, device=device))

    @staticmethod
    def _score_to_logit(score: torch.Tensor) -> torch.Tensor:
        score = score.clamp(min=1e-4, max=1.0 - 1e-4)
        return torch.logit(score)

    @staticmethod
    def build_confidence_features(lm_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        probs = lm_logits.softmax(dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        top1_prob = top2[..., 0]
        top2_prob = top2[..., 1]
        low_conf = 1.0 - top1_prob
        margin = top1_prob - top2_prob
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)
        entropy = entropy / math.log(lm_logits.shape[-1])
        features = torch.stack((top1_prob, low_conf, margin, entropy), dim=-1)
        return features, low_conf

    def forward(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual_hidden = self.up_proj(hidden_states)
        if lm_logits is not None:
            conf_features, low_conf = self.build_confidence_features(lm_logits.float())
            residual_hidden = residual_hidden + self.conf_proj(conf_features.to(hidden_states.dtype))
            base_logit = self._score_to_logit(low_conf)
        else:
            base_logit = hidden_states.new_zeros(hidden_states.shape[:-1])
        residual_logit = self.down_proj(F.gelu(residual_hidden)).squeeze(-1)
        return self.base_scale * base_logit + self.residual_scale * residual_logit

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        legacy_key_map = {
            f"{prefix}0.weight": f"{prefix}up_proj.weight",
            f"{prefix}0.bias": f"{prefix}up_proj.bias",
            f"{prefix}2.weight": f"{prefix}down_proj.weight",
            f"{prefix}2.bias": f"{prefix}down_proj.bias",
        }
        for legacy_key, new_key in legacy_key_map.items():
            if legacy_key in state_dict and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(legacy_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value.strip())
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value.strip())
    except Exception:
        return default


def _head_marker_path() -> str:
    return os.getenv("SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH", "").strip()


def _write_head_marker(weight_name: str):
    path = _head_marker_path()
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"loaded": True, "weight_name": weight_name, "pid": os.getpid()}, f)


def _load_gap_remask_head_from_checkpoint(module: nn.Module) -> bool:
    model_path = (
        os.getenv("SDAR_LMDEPLOY_MODEL_PATH", "").strip()
        or os.getenv("SDAR_MODEL_PATH", "").strip()
    )
    if not model_path or not os.path.isdir(model_path):
        return False
    try:
        from safetensors import safe_open
    except Exception:
        return False

    import glob

    state = module.state_dict()
    loaded = False
    for shard_path in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        try:
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for name, target in state.items():
                    weight_key = f"gap_remask_head.{name}"
                    if weight_key not in keys:
                        continue
                    tensor = f.get_tensor(weight_key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        continue
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                    loaded = True
                    _write_head_marker(weight_key)
        except Exception:
            continue
    return loaded


def reset_remask_trace():
    global _REMASK_TRACE, _REMASKED_BLOCK_KEYS
    _REMASK_TRACE = dict(
        steps_with_remask=0,
        total_remasked_tokens=0,
        remasked_tokens_per_step=[],
        eligible_tokens_per_step=[],
        mask_tokens_per_step=[],
        visible_tokens_per_step=[],
        masked_tokens_per_step=[],
        cached_tokens_per_step=[],
        selected_positions_per_step=[],
        selected_blocks_per_step=[],
        max_remask_prob=0.0,
        mean_eligible_remask_prob=0.0,
        eligible_prob_samples=0,
        gap_logits_missing_steps=0,
        gap_logits_shape_mismatch_steps=0,
        get_logits_hook_steps=0,
        gap_logits_set_steps=0,
    )
    _REMASKED_BLOCK_KEYS = set()


def get_remask_trace():
    if not _REMASK_TRACE:
        reset_remask_trace()
    return dict(_REMASK_TRACE)


def gap_remask_head_loaded() -> bool:
    return bool(_GAP_REMASK_HEAD_LOADED)


def _append_step_trace(record: dict):
    path = os.getenv("SDAR_LMDEPLOY_REMASK_STEP_TRACE_PATH", "").strip()
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def _patch_strategy_parser():
    from lmdeploy.pytorch.config import UnmaskingStrategy

    if getattr(UnmaskingStrategy.from_str, "_sdar_gap_remask_patched", False):
        return
    original_from_str = UnmaskingStrategy.from_str.__func__

    @classmethod
    def from_str(cls, strategy: str):
        if str(strategy).lower() == GAP_REMASK_STRATEGY:
            return GAP_REMASK_STRATEGY
        return original_from_str(cls, strategy)

    from_str._sdar_gap_remask_patched = True
    UnmaskingStrategy.from_str = from_str


def _patch_sdar_model():
    from lmdeploy.pytorch.models.sdar import SDARForCausalLM
    from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

    if getattr(SDARForCausalLM, "_sdar_gap_remask_patched", False):
        return

    original_init = SDARForCausalLM.__init__
    original_get_logits = SDARForCausalLM.get_logits

    def __init__(self, config, ctx_mgr, dtype=None, device=None):
        if not hasattr(config, 'pad_token_id') or config.pad_token_id is None:
            config.pad_token_id = getattr(config, 'eos_token_id', None)
            if config.pad_token_id is None:
                config.pad_token_id = getattr(config, 'bos_token_id', 0)
        original_init(self, config, ctx_mgr, dtype=dtype, device=device)
        self.gap_remask_head = _GapRemaskHead(
            int(config.hidden_size),
            dtype=dtype,
            device=device,
        )
        global _GAP_REMASK_HEAD_LOADED
        if _load_gap_remask_head_from_checkpoint(self.gap_remask_head):
            _GAP_REMASK_HEAD_LOADED = True

    def get_gap_remask_logits(self, hidden_states: torch.Tensor, lm_logits: Optional[torch.Tensor] = None):
        if lm_logits is None:
            lm_logits = original_get_logits(self, hidden_states)
        return self.gap_remask_head(hidden_states, lm_logits.float()).float()

    def get_logits(self, hidden_states: torch.Tensor):
        global _LAST_GAP_REMASK_LOGITS
        lm_logits = original_get_logits(self, hidden_states)
        try:
            _LAST_GAP_REMASK_LOGITS = self.get_gap_remask_logits(hidden_states, lm_logits)
        except Exception:
            _LAST_GAP_REMASK_LOGITS = None
        return lm_logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        global _GAP_REMASK_HEAD_LOADED
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                continue
            if self.config.tie_word_embeddings and "lm_head.weight" in name:
                continue
            if name.startswith("gap_remask_head."):
                _GAP_REMASK_HEAD_LOADED = True
                _write_head_marker(name)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                load_weight(param, loaded_weight, shard_id=shard_id)
                break
            else:
                if name not in params_dict:
                    continue
                load_weight(params_dict[name], loaded_weight)

    SDARForCausalLM.__init__ = __init__
    SDARForCausalLM.get_gap_remask_logits = get_gap_remask_logits
    SDARForCausalLM.get_logits = get_logits
    SDARForCausalLM.load_weights = load_weights
    SDARForCausalLM._sdar_gap_remask_patched = True


def _patch_dllm_model_agent_strategy():
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.config import UnmaskingStrategy
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMModelAgentStrategy

    if getattr(DLLMModelAgentStrategy, "_sdar_gap_remask_patched", False):
        return

    original_post_sampling = DLLMModelAgentStrategy.post_sampling

    def post_sampling(self, inputs, logits, next_token_ids, extra_inputs, **kwargs):
        global _LAST_GAP_REMASK_LOGITS
        if not _REMASK_TRACE:
            reset_remask_trace()

        gap_logits = kwargs.pop("gap_remask_logits", None)
        if gap_logits is None:
            gap_logits = _LAST_GAP_REMASK_LOGITS
        _LAST_GAP_REMASK_LOGITS = None
        _REMASK_TRACE["get_logits_hook_steps"] += 1

        dllm_config = getattr(getattr(self, "unmasking_processor", None), "dllm_config", None)
        original_strategy = getattr(dllm_config, "unmasking_strategy", None)
        if original_strategy == GAP_REMASK_STRATEGY:
            dllm_config.unmasking_strategy = UnmaskingStrategy.LOW_CONFIDENCE_DYNAMIC
        try:
            next_token_ids, extra_inputs = original_post_sampling(
                self, inputs, logits, next_token_ids, extra_inputs, **kwargs
            )
        finally:
            if original_strategy == GAP_REMASK_STRATEGY:
                dllm_config.unmasking_strategy = original_strategy

        if gap_logits is None:
            _REMASK_TRACE["gap_logits_missing_steps"] += 1
            return next_token_ids, extra_inputs
        if extra_inputs is None or getattr(extra_inputs, "dllm_mask", None) is None:
            _REMASK_TRACE["gap_logits_missing_steps"] += 1
            return next_token_ids, extra_inputs

        try:
            dllm_mask = extra_inputs.dllm_mask
            gap_logits = gap_logits.reshape(-1).to(device=dllm_mask.device)
            if int(gap_logits.numel()) < int(dllm_mask.numel()):
                _REMASK_TRACE["gap_logits_shape_mismatch_steps"] += 1
                return next_token_ids, extra_inputs
            if int(gap_logits.numel()) > int(dllm_mask.numel()):
                gap_logits = gap_logits[-int(dllm_mask.numel()):]

            remask_probs = torch.sigmoid(gap_logits.float())
            visible = dllm_mask == consts.DLLM_UNMASKED
            _REMASK_TRACE["mask_tokens_per_step"].append(int(dllm_mask.numel()))
            _REMASK_TRACE["visible_tokens_per_step"].append(int(visible.sum().item()))
            _REMASK_TRACE["masked_tokens_per_step"].append(int((dllm_mask == consts.DLLM_MASKED).sum().item()))
            _REMASK_TRACE["cached_tokens_per_step"].append(int((dllm_mask == consts.DLLM_CACHED).sum().item()))
            if not visible.any():
                return next_token_ids, extra_inputs

            threshold = _env_float("SDAR_LMDEPLOY_REPAIR_THRESHOLD", _env_float("SDAR_REMASK_THRESHOLD", 0.5))
            max_repair_tokens = max(1, _env_int("SDAR_LMDEPLOY_MAX_REPAIR_TOKENS", _env_int("SDAR_MAX_REMASK_CANDIDATES", 1)))
            start_block = max(0, _env_int("SDAR_LMDEPLOY_REPAIR_START_BLOCK", _env_int("SDAR_REMASK_START_BLOCK", 0)))
            block_size = max(1, int(getattr(self, "block_size", _env_int("SDAR_BLOCK_LENGTH", 4))))
            seq_len = int(dllm_mask.numel())
            step_index = max(0, len(_REMASK_TRACE["mask_tokens_per_step"]) - 1)
            positions = torch.arange(seq_len, device=dllm_mask.device, dtype=torch.long)
            # LMDeploy only exposes the active DLM window here, so block ids are
            # local to that window unless the runtime reports absolute positions.
            position_ids = getattr(inputs, "position_ids", None)
            if position_ids is not None:
                try:
                    flat_pos = position_ids.reshape(-1)
                    if int(flat_pos.numel()) >= seq_len:
                        positions = flat_pos[-seq_len:].to(device=dllm_mask.device)
                except Exception:
                    pass
            block_ids = torch.div(positions, block_size, rounding_mode="floor")
            if int(block_ids.max().item()) == 0 and start_block > 0:
                current_block_key = step_index // block_size
                if current_block_key in _REMASKED_BLOCK_KEYS:
                    return next_token_ids, extra_inputs
                start_reached = step_index >= start_block * block_size
                eligible = visible if start_reached else torch.zeros_like(visible, dtype=torch.bool)
            else:
                current_block_key = int(block_ids.max().item())
                if current_block_key in _REMASKED_BLOCK_KEYS:
                    return next_token_ids, extra_inputs
                eligible = visible & (block_ids >= start_block)

            if not eligible.any():
                return next_token_ids, extra_inputs
            eligible_probs = remask_probs[eligible]
            _REMASK_TRACE["eligible_tokens_per_step"].append(int(eligible.sum().item()))
            _REMASK_TRACE["eligible_prob_samples"] += int(eligible_probs.numel())
            _REMASK_TRACE["max_remask_prob"] = max(
                float(_REMASK_TRACE["max_remask_prob"]),
                float(eligible_probs.max().item()),
            )
            old_mean = float(_REMASK_TRACE["mean_eligible_remask_prob"])
            old_n = int(_REMASK_TRACE["eligible_prob_samples"]) - int(eligible_probs.numel())
            new_n = int(eligible_probs.numel())
            _REMASK_TRACE["mean_eligible_remask_prob"] = (
                (old_mean * old_n) + float(eligible_probs.mean().item()) * new_n
            ) / max(1, old_n + new_n)

            candidates = eligible & remask_probs.ge(threshold)
            if not candidates.any():
                return next_token_ids, extra_inputs
            candidate_indices = torch.nonzero(candidates, as_tuple=False).flatten()
            candidate_scores = remask_probs[candidate_indices]
            topk = min(max_repair_tokens, int(candidate_indices.numel()))
            selected_local = torch.topk(candidate_scores, k=topk, sorted=False).indices
            selected_indices = candidate_indices[selected_local]

            remask_mask = torch.zeros_like(dllm_mask, dtype=torch.bool)
            remask_mask[selected_indices] = True
            dllm_mask = dllm_mask.clone()
            dllm_mask[remask_mask] = consts.DLLM_MASKED
            extra_inputs.dllm_mask = dllm_mask

            remasked = int(remask_mask.sum().item())
            if remasked > 0:
                _REMASKED_BLOCK_KEYS.add(current_block_key)
                _REMASK_TRACE["steps_with_remask"] += 1
                _REMASK_TRACE["total_remasked_tokens"] += remasked
                _REMASK_TRACE["remasked_tokens_per_step"].append(remasked)
                _REMASK_TRACE["selected_positions_per_step"].append(selected_indices.detach().cpu().tolist())
                _REMASK_TRACE["selected_blocks_per_step"].append(block_ids[selected_indices].detach().cpu().tolist())
                _REMASK_TRACE["gap_logits_set_steps"] += 1
                if _env_flag("SDAR_LMDEPLOY_GAP_REMASK_DEBUG", False):
                    _append_step_trace(
                        dict(
                            event="native_runtime_remask",
                            threshold=float(threshold),
                            remasked_tokens=remasked,
                            candidate_count=int(candidate_indices.numel()),
                            selected_positions=selected_indices.detach().cpu().tolist(),
                            selected_probs=remask_probs[selected_indices].detach().cpu().tolist(),
                            dllm_mask_len=int(dllm_mask.numel()),
                        )
                    )
        except Exception as exc:
            if _env_flag("SDAR_LMDEPLOY_GAP_REMASK_DEBUG", False):
                _append_step_trace(dict(event="native_runtime_remask_error", error=str(exc)))
            return next_token_ids, extra_inputs

        return next_token_ids, extra_inputs

    DLLMModelAgentStrategy.post_sampling = post_sampling
    DLLMModelAgentStrategy._sdar_gap_remask_patched = True


def apply_gap_remask_patch():
    global _PATCHED
    if _PATCHED:
        return
    _patch_strategy_parser()
    _patch_sdar_model()
    _patch_dllm_model_agent_strategy()
    _PATCHED = True


def new_head_marker_path() -> str:
    marker_path = os.getenv("SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH", "").strip()
    if marker_path:
        return marker_path
    marker_path = os.path.join(
        tempfile.gettempdir(),
        f"sdar_gap_remask_head_loaded_{os.getpid()}.json",
    )
    os.environ["SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH"] = marker_path
    return marker_path


reset_remask_trace()
