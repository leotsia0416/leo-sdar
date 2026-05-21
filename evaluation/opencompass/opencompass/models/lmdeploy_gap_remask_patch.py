"""Runtime patches for a native frontier-block GAP remask route on installed LMDeploy."""

from collections.abc import Iterable
import os

import torch
from torch import nn


GAP_REMASK_STRATEGY = 'gap_remask'
_PATCHED = False
_GAP_REMASK_HEAD_LOADED = False
_LAST_GAP_REMASK_LOGITS = None
_REMASK_TRACE = dict(
    steps_with_remask=0,
    total_remasked_tokens=0,
    remasked_tokens_per_step=[],
    total_eligible_blocks=0,
    eligible_blocks_per_step=[],
    max_remask_prob=0.0,
    mean_eligible_remask_prob=0.0,
    eligible_prob_samples=0,
    gap_logits_missing_steps=0,
    pre_unmasked_blocks_total=0,
    pre_unmasked_blocks_per_step=[],
    get_logits_hook_steps=0,
    gap_logits_set_steps=0,
)
_STEP_DEBUG_COUNTER = 0


class _SDARMLPScalarHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        bias: bool = True,
        dtype=None,
        device=None,
    ):
        super().__init__()
        self.up_proj = nn.Linear(
            input_dim,
            hidden_dim,
            bias=True,
            dtype=dtype,
            device=device,
        )
        self.act = nn.SiLU()
        self.down_proj = nn.Linear(
            hidden_dim,
            1,
            bias=bias,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.up_proj(hidden_states)))


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float_env_any(names: list[str], default: float) -> float:
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def _int_env_any(names: list[str], default: int) -> int:
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return default


def _step_trace_path() -> str:
    return os.getenv('SDAR_LMDEPLOY_REMASK_STEP_TRACE_PATH', '').strip()


def _tensor_shape(value) -> list[int] | None:
    if value is None or not hasattr(value, 'shape'):
        return None
    return [int(x) for x in value.shape]


def _append_step_trace(record: dict):
    path = _step_trace_path()
    if not path:
        return
    import json

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=True) + '\n')


def gap_remask_head_loaded() -> bool:
    return _GAP_REMASK_HEAD_LOADED


def reset_remask_trace():
    global _REMASK_TRACE, _STEP_DEBUG_COUNTER
    _STEP_DEBUG_COUNTER = 0
    _REMASK_TRACE = dict(
        steps_with_remask=0,
        total_remasked_tokens=0,
        remasked_tokens_per_step=[],
        total_eligible_blocks=0,
        eligible_blocks_per_step=[],
        max_remask_prob=0.0,
        mean_eligible_remask_prob=0.0,
        eligible_prob_samples=0,
        gap_logits_missing_steps=0,
        pre_unmasked_blocks_total=0,
        pre_unmasked_blocks_per_step=[],
        get_logits_hook_steps=0,
        gap_logits_set_steps=0,
    )


def get_remask_trace():
    return dict(_REMASK_TRACE)


def _record_remask(remask_mask: torch.Tensor):
    remasked = int(remask_mask.sum().item())
    if remasked <= 0:
        return
    _REMASK_TRACE['steps_with_remask'] += 1
    _REMASK_TRACE['total_remasked_tokens'] += remasked
    _REMASK_TRACE['remasked_tokens_per_step'].append(remasked)


def _record_gap_probe(eligible: torch.Tensor, remask_probs: torch.Tensor):
    eligible_blocks = int(eligible.sum().item())
    _REMASK_TRACE['total_eligible_blocks'] += eligible_blocks
    _REMASK_TRACE['eligible_blocks_per_step'].append(eligible_blocks)
    if eligible_blocks <= 0:
        return
    eligible_probs = remask_probs[eligible]
    if eligible_probs.numel() <= 0:
        return
    current_max = float(eligible_probs.max().item())
    current_mean = float(eligible_probs.mean().item())
    _REMASK_TRACE['max_remask_prob'] = max(
        _REMASK_TRACE['max_remask_prob'],
        current_max,
    )
    total_samples = _REMASK_TRACE['eligible_prob_samples']
    prev_mean = _REMASK_TRACE['mean_eligible_remask_prob']
    new_samples = int(eligible_probs.numel())
    _REMASK_TRACE['mean_eligible_remask_prob'] = (
        (prev_mean * total_samples) + (current_mean * new_samples)
    ) / (total_samples + new_samples)
    _REMASK_TRACE['eligible_prob_samples'] = total_samples + new_samples


def _sample_or_topk(scores: torch.Tensor, budget: int, temperature: float) -> torch.Tensor:
    if budget <= 0 or scores.numel() <= 0:
        return scores.new_empty((0,), dtype=torch.long)
    budget = min(int(budget), int(scores.numel()))
    if temperature > 0.0 and scores.numel() > 1:
        probs = torch.softmax(scores.float() / max(temperature, 1e-6), dim=0)
        sampled_idx = torch.multinomial(probs, num_samples=budget, replacement=False)
        sampled_scores = scores[sampled_idx]
        sampled_order = torch.argsort(sampled_scores, descending=True)
        return sampled_idx[sampled_order]
    return torch.argsort(scores, descending=True)[:budget]


def _sequence_ids_from_history_lengths(history_lengths: torch.Tensor) -> torch.Tensor:
    if history_lengths.numel() <= 0:
        return history_lengths.new_zeros((0,), dtype=torch.long)
    seq_ids = torch.zeros_like(history_lengths, dtype=torch.long)
    if history_lengths.numel() == 1:
        return seq_ids
    boundaries = history_lengths[1:] < history_lengths[:-1]
    seq_ids[1:] = torch.cumsum(boundaries.to(dtype=torch.long), dim=0)
    return seq_ids


def _record_pre_step_state(
    prev_block_unmasked: torch.Tensor,
    gap_remask_logits_present: bool,
):
    count = int(prev_block_unmasked.sum().item())
    _REMASK_TRACE['pre_unmasked_blocks_total'] += count
    _REMASK_TRACE['pre_unmasked_blocks_per_step'].append(count)
    if not gap_remask_logits_present:
        _REMASK_TRACE['gap_logits_missing_steps'] += 1


def _patch_strategy_parser():
    from lmdeploy.pytorch.config import UnmaskingStrategy

    if getattr(UnmaskingStrategy.from_str, '_sdar_gap_remask_patched', False):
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

    if getattr(SDARForCausalLM, '_sdar_gap_remask_patched', False):
        return

    original_init = SDARForCausalLM.__init__

    def __init__(self, config, ctx_mgr, dtype=None, device=None):
        original_init(self, config, ctx_mgr, dtype=dtype, device=device)
        hidden_dim = max(
            128,
            int(getattr(config, 'remask_head_hidden_dim', config.hidden_size // 4)),
        )
        self.gap_remask_head = _SDARMLPScalarHead(
            config.hidden_size,
            hidden_dim,
            bias=True,
            dtype=dtype,
            device=device,
        )

    def get_gap_remask_logits(self, hidden_states: torch.Tensor):
        return self.gap_remask_head(hidden_states).squeeze(-1).float()

    original_get_logits = SDARForCausalLM.get_logits

    def get_logits(self, hidden_states: torch.Tensor):
        global _LAST_GAP_REMASK_LOGITS
        try:
            _LAST_GAP_REMASK_LOGITS = self.get_gap_remask_logits(hidden_states)
        except Exception:
            _LAST_GAP_REMASK_LOGITS = None
        return original_get_logits(self, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        global _GAP_REMASK_HEAD_LOADED
        stacked_params_mapping = [
            ('.qkv_proj', '.q_proj', 'q'),
            ('.qkv_proj', '.k_proj', 'k'),
            ('.qkv_proj', '.v_proj', 'v'),
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if 'rotary_emb.cos_cached' in name or 'rotary_emb.sin_cached' in name:
                continue
            if self.config.tie_word_embeddings and 'lm_head.weight' in name:
                continue
            if name.startswith('gap_remask_head.'):
                _GAP_REMASK_HEAD_LOADED = True

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if mapped_name not in params_dict:
                    continue
                name = mapped_name
                param = params_dict[name]
                load_weight(param, loaded_weight, shard_id=shard_id)
                break
            else:
                if name not in params_dict:
                    continue
                param = params_dict[name]
                load_weight(param, loaded_weight)

    SDARForCausalLM.__init__ = __init__
    SDARForCausalLM.get_gap_remask_logits = get_gap_remask_logits
    SDARForCausalLM.get_logits = get_logits
    SDARForCausalLM.load_weights = load_weights
    SDARForCausalLM._sdar_gap_remask_patched = True


def _patch_dllm_model_agent_strategy():
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMModelAgentStrategy

    if getattr(DLLMModelAgentStrategy, '_sdar_gap_remask_patched', False):
        return

    original_post_sampling = DLLMModelAgentStrategy.post_sampling

    def post_sampling(self, inputs, logits, next_token_ids, extra_inputs):
        global _LAST_GAP_REMASK_LOGITS

        next_token_ids, extra_inputs = original_post_sampling(
            self,
            inputs,
            logits,
            next_token_ids,
            extra_inputs,
        )

        gap_logits = _LAST_GAP_REMASK_LOGITS
        _LAST_GAP_REMASK_LOGITS = None
        _REMASK_TRACE['get_logits_hook_steps'] += 1

        if gap_logits is None or extra_inputs is None or getattr(extra_inputs, 'dllm_mask', None) is None:
            return next_token_ids, extra_inputs

        try:
            dllm_mask = extra_inputs.dllm_mask
            if dllm_mask is None or dllm_mask.numel() <= 0:
                return next_token_ids, extra_inputs

            input_ids = inputs.input_ids
            input_ids = self.slice_outputs(input_ids.flatten(), inputs.seq_length)
            position_ids = inputs.position_ids
            position_ids = self.slice_outputs(position_ids.flatten(), inputs.seq_length)

            if gap_logits.numel() != dllm_mask.numel():
                return next_token_ids, extra_inputs

            remask_threshold = _float_env_any(
                ['SDAR_LMDEPLOY_REPAIR_THRESHOLD', 'SDAR_REMASK_THRESHOLD'],
                0.5,
            )
            repair_start_block = _int_env_any(
                ['SDAR_LMDEPLOY_REPAIR_START_BLOCK', 'SDAR_REMASK_START_BLOCK'],
                0,
            )
            max_repair_tokens = _int_env_any(
                ['SDAR_LMDEPLOY_MAX_REPAIR_TOKENS', 'SDAR_MAX_REPAIR_TOKENS'],
                3,
            )
            net_growth_tokens = _int_env_any(
                ['SDAR_LMDEPLOY_NET_GROWTH_TOKENS', 'SDAR_NET_GROWTH_TOKENS'],
                1,
            )
            policy_temperature = _float_env_any(
                ['SDAR_LMDEPLOY_POLICY_TEMPERATURE', 'SDAR_POLICY_TEMPERATURE'],
                0.0,
            )

            block_length = int(self.block_size)
            current_blocks = torch.div(position_ids, block_length, rounding_mode='floor')
            remask_probs = torch.sigmoid(gap_logits.float())

            eligible = (
                (dllm_mask == consts.DLLM_UNMASKED)
                & (current_blocks >= repair_start_block)
            )
            _record_pre_step_state(eligible, True)
            _record_gap_probe(eligible, remask_probs)

            candidate_mask = eligible & (remask_probs >= remask_threshold)
            if candidate_mask.sum().item() <= 0:
                return next_token_ids, extra_inputs

            candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
            budget = max(0, int(max_repair_tokens) - int(net_growth_tokens))
            selected_local = _sample_or_topk(remask_probs[candidate_indices], budget, policy_temperature)
            if selected_local.numel() <= 0:
                return next_token_ids, extra_inputs

            selected_indices = candidate_indices[selected_local]
            remask_mask = torch.zeros_like(dllm_mask, dtype=torch.bool)
            remask_mask[selected_indices] = True
            _record_remask(remask_mask)

            dllm_mask = dllm_mask.clone()
            dllm_mask[remask_mask] = consts.DLLM_MASKED
            extra_inputs.dllm_mask = dllm_mask
            _REMASK_TRACE['gap_logits_set_steps'] += 1

            debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
            if debug_flag in {'1', 'true', 'yes', 'on'}:
                global _STEP_DEBUG_COUNTER
                _STEP_DEBUG_COUNTER += 1
                _append_step_trace(
                    dict(
                        step=_STEP_DEBUG_COUNTER,
                        remask_threshold=remask_threshold,
                        repair_start_block=repair_start_block,
                        max_repair_tokens=max_repair_tokens,
                        net_growth_tokens=net_growth_tokens,
                        policy_temperature=policy_temperature,
                        candidate_count=int(candidate_indices.numel()),
                        selected_count=int(selected_indices.numel()),
                        selected_positions=position_ids[selected_indices].tolist(),
                        selected_blocks=current_blocks[selected_indices].tolist(),
                        dllm_mask_shape=_tensor_shape(dllm_mask),
                        gap_logits_shape=_tensor_shape(gap_logits),
                    )
                )
        except Exception:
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
