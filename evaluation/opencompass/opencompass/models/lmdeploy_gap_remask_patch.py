"""Runtime patches for a native frontier-block GAP remask route on installed LMDeploy."""

from collections.abc import Iterable
import inspect
import json
import os

import torch
from torch import nn


GAP_REMASK_STRATEGY = 'gap_remask'
_PATCHED = False
_GAP_REMASK_HEAD_LOADED = False
_LAST_GAP_REMASK_LOGITS = None
_LAST_GAP_REMASK_ANALYSIS_LOGITS = None
_LAST_GAP_REMASK_ANALYSIS_MASK = None
_AUX_ANALYSIS_MODEL = None
_AUX_ANALYSIS_MODEL_DEVICE = None
_AUX_ANALYSIS_MODEL_ERROR = None
_AUX_ANALYSIS_MODEL_LOAD_FAILED = False
_TRACE_TOKENIZER = None
_TRACE_TOKENIZER_ERROR = None
_HISTORY_ROLLBACK_COOLDOWN = 0
_HISTORY_ROLLBACK_ACTIVE = 0
_HISTORY_REPAIR_STEPS_REMAINING = 0
_SINGLE_BLOCK_REMASK_STEPS = 0
_SINGLE_BLOCK_STALL_SIGNATURE = None
_SINGLE_BLOCK_STALL_COUNT = 0
_PENDING_PREFILL_WINDOW_BY_SESSION = {}
_FORCE_FULL_WINDOW_TOKENS = 0
_LAST_HISTORY_ROLLBACK_OUTPUT_TOKENS = 0
_REMASK_TRACE = dict(
    steps_with_remask=0,
    total_remasked_tokens=0,
    remasked_tokens_per_step=[],
    total_eligible_blocks=0,
    eligible_blocks_per_step=[],
    eligible_unique_blocks_per_step=[],
    eligible_block_ids_per_step=[],
    dllm_masked_tokens=0,
    dllm_unmasked_tokens=0,
    dllm_cached_tokens=0,
    editable_visible_tokens=0,
    editable_visible_tokens_per_step=[],
    max_remask_prob=0.0,
    mean_eligible_remask_prob=0.0,
    eligible_prob_samples=0,
    gap_logits_missing_steps=0,
    gap_logits_shape_mismatch_steps=0,
    pre_unmasked_blocks_total=0,
    pre_unmasked_blocks_per_step=[],
    get_logits_hook_steps=0,
    gap_logits_set_steps=0,
    history_rollback_events=0,
    history_rollback_tokens=0,
    history_rollback_window_tokens=[],
    last_history_rollback_output_tokens=0,
    selected_positions_per_step=[],
    selected_blocks_per_step=[],
    aux_analysis_runs=0,
    aux_analysis_selected_tokens=0,
    aux_analysis_selected_blocks_per_step=[],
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


def _env_flag_any(names: list[str], default: bool = False) -> bool:
    for name in names:
        value = os.getenv(name)
        if value is None:
            continue
        return value.strip().lower() in {'1', 'true', 'yes', 'on'}
    return default


def _step_trace_path() -> str:
    return os.getenv('SDAR_LMDEPLOY_REMASK_STEP_TRACE_PATH', '').strip()


def _tensor_shape(value) -> list[int] | None:
    if value is None or not hasattr(value, 'shape'):
        return None
    return [int(x) for x in value.shape]


def _tensor_preview(value, limit: int = 8):
    if value is None or not hasattr(value, 'flatten'):
        return None
    try:
        return value.flatten()[:limit].detach().cpu().tolist()
    except Exception:
        return None


def _tensor_list(value):
    if value is None or not hasattr(value, 'detach'):
        return None
    try:
        return value.detach().cpu().tolist()
    except Exception:
        return None


def _load_trace_tokenizer():
    global _TRACE_TOKENIZER, _TRACE_TOKENIZER_ERROR
    if _TRACE_TOKENIZER is not None:
        return _TRACE_TOKENIZER
    if _TRACE_TOKENIZER_ERROR is not None:
        return None

    model_path = (
        os.getenv('SDAR_LMDEPLOY_MODEL_PATH', '').strip()
        or os.getenv('SDAR_MODEL_PATH', '').strip()
    )
    if not model_path:
        _TRACE_TOKENIZER_ERROR = 'missing_model_path'
        return None

    try:
        from transformers import AutoTokenizer

        _TRACE_TOKENIZER = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        return _TRACE_TOKENIZER
    except Exception as exc:
        _TRACE_TOKENIZER_ERROR = f'{type(exc).__name__}: {exc}'
        return None


def _decode_token_ids(token_ids):
    tokenizer = _load_trace_tokenizer()
    if tokenizer is None:
        return None
    try:
        return [
            dict(
                token_id=int(token_id),
                piece=str(tokenizer.convert_ids_to_tokens([int(token_id)])[0]),
                text=str(
                    tokenizer.decode([int(token_id)], skip_special_tokens=False)
                ),
            )
            for token_id in token_ids
        ]
    except Exception:
        return None


def _special_token_mask(token_ids, device=None):
    token_id_list = [int(token_id) for token_id in token_ids]
    mask = torch.zeros(len(token_id_list), dtype=torch.bool, device=device)
    tokenizer = _load_trace_tokenizer()
    if tokenizer is None:
        return mask
    try:
        special_ids = set(int(token_id) for token_id in tokenizer.all_special_ids)
    except Exception:
        special_ids = set()
    if not special_ids:
        return mask
    return torch.as_tensor(
        [token_id in special_ids for token_id in token_id_list],
        dtype=torch.bool,
        device=device,
    )


def _suffix_from_first_eos_mask(token_ids, device=None):
    token_id_list = [int(token_id) for token_id in token_ids]
    mask = torch.zeros(len(token_id_list), dtype=torch.bool, device=device)
    tokenizer = _load_trace_tokenizer()
    if tokenizer is None:
        return mask

    eos_ids = []
    try:
        eos_token_id = getattr(tokenizer, 'eos_token_id', None)
        if eos_token_id is not None:
            if isinstance(eos_token_id, Iterable) and not isinstance(
                eos_token_id, (str, bytes)
            ):
                eos_ids.extend(int(token_id) for token_id in eos_token_id)
            else:
                eos_ids.append(int(eos_token_id))
    except Exception:
        pass
    try:
        eos_token_ids = getattr(tokenizer, 'eos_token_ids', None)
        if eos_token_ids is not None:
            eos_ids.extend(int(token_id) for token_id in eos_token_ids)
    except Exception:
        pass

    eos_id_set = set(eos_ids)
    if not eos_id_set:
        return mask

    first_eos_index = None
    for idx, token_id in enumerate(token_id_list):
        if token_id in eos_id_set:
            first_eos_index = idx
            break
    if first_eos_index is None:
        return mask

    mask[first_eos_index:] = True
    return mask


def _eligible_content_mask(token_ids, device=None):
    token_id_list = [int(token_id) for token_id in token_ids]
    if not token_id_list:
        return torch.zeros(0, dtype=torch.bool, device=device)
    special_mask = _special_token_mask(token_id_list, device=device)
    eos_suffix_mask = _suffix_from_first_eos_mask(token_id_list, device=device)
    return ~(special_mask | eos_suffix_mask)


def _selected_token_contexts(
    token_ids,
    positions,
    selected_indices,
    *,
    radius: int,
):
    if token_ids is None:
        return None
    token_id_list = list(token_ids)
    decoded = _decode_token_ids(token_id_list)
    if decoded is None:
        return None

    contexts = []
    for local_idx in _tensor_list(selected_indices) or []:
        local_idx = int(local_idx)
        start = max(0, local_idx - radius)
        end = min(len(token_id_list), local_idx + radius + 1)
        contexts.append(
            dict(
                local_index=local_idx,
                absolute_position=int(positions[local_idx].item()),
                focus=decoded[local_idx],
                window_start=start,
                window_end=end,
                window=decoded[start:end],
            )
        )
    return contexts


def _effective_remask_runtime(
    remask_threshold: float,
    max_repair_tokens: int,
    net_growth_tokens: int,
    max_single_block_remask_steps: int,
):
    easy_trigger = _env_flag_any(
        [
            'SDAR_LMDEPLOY_REMASK_EASY_TRIGGER',
            'SDAR_REMASK_EASY_TRIGGER',
        ],
        False,
    )
    threshold_delta = _float_env_any(
        [
            'SDAR_LMDEPLOY_REMASK_THRESHOLD_DELTA',
            'SDAR_REMASK_THRESHOLD_DELTA',
        ],
        0.05 if easy_trigger else 0.0,
    )
    repair_bonus = _int_env_any(
        [
            'SDAR_LMDEPLOY_MAX_REPAIR_TOKENS_BONUS',
            'SDAR_MAX_REPAIR_TOKENS_BONUS',
        ],
        1 if easy_trigger else 0,
    )
    step_bonus = _int_env_any(
        [
            'SDAR_LMDEPLOY_MAX_SINGLE_BLOCK_REMASK_STEPS_BONUS',
            'SDAR_MAX_SINGLE_BLOCK_REMASK_STEPS_BONUS',
        ],
        4 if easy_trigger else 0,
    )

    effective_threshold = min(
        1.0,
        max(0.0, float(remask_threshold) - float(threshold_delta)),
    )
    effective_max_repair_tokens = max(0, int(max_repair_tokens) + int(repair_bonus))
    effective_net_growth_tokens = min(
        effective_max_repair_tokens,
        max(0, int(net_growth_tokens)),
    )
    if max_single_block_remask_steps < 0:
        effective_max_single_block_remask_steps = max_single_block_remask_steps
    else:
        effective_max_single_block_remask_steps = max(
            0,
            int(max_single_block_remask_steps) + int(step_bonus),
        )

    return dict(
        easy_trigger=easy_trigger,
        threshold_delta=float(threshold_delta),
        repair_bonus=int(repair_bonus),
        step_bonus=int(step_bonus),
        remask_threshold=effective_threshold,
        max_repair_tokens=effective_max_repair_tokens,
        net_growth_tokens=effective_net_growth_tokens,
        max_single_block_remask_steps=effective_max_single_block_remask_steps,
    )


def _append_step_trace(record: dict):
    path = _step_trace_path()
    if not path:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=True) + '\n')


def _head_load_marker_path() -> str:
    return os.getenv('SDAR_LMDEPLOY_REMASK_HEAD_MARKER_PATH', '').strip()


def _write_head_load_marker(weight_name: str):
    path = _head_load_marker_path()
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'loaded': True,
                'weight_name': weight_name,
                'pid': os.getpid(),
            },
            f,
            ensure_ascii=True,
        )


def _load_gap_remask_head_from_checkpoint(module: nn.Module) -> bool:
    model_path = (
        os.getenv('SDAR_LMDEPLOY_MODEL_PATH', '').strip()
        or os.getenv('SDAR_MODEL_PATH', '').strip()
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
    for shard_path in sorted(glob.glob(os.path.join(model_path, '*.safetensors'))):
        try:
            with safe_open(shard_path, framework='pt', device='cpu') as f:
                for key in list(state.keys()):
                    weight_key = f'gap_remask_head.{key}'
                    if weight_key not in f.keys():
                        continue
                    tensor = f.get_tensor(weight_key)
                    target = state[key]
                    if tuple(tensor.shape) != tuple(target.shape):
                        continue
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                    loaded = True
        except Exception:
            continue

    if loaded:
        _write_head_load_marker('manual_checkpoint_load:gap_remask_head')
    return loaded


def gap_remask_head_loaded() -> bool:
    return _GAP_REMASK_HEAD_LOADED


def reset_remask_trace():
    global _REMASK_TRACE, _STEP_DEBUG_COUNTER
    global _HISTORY_ROLLBACK_COOLDOWN, _HISTORY_ROLLBACK_ACTIVE
    global _HISTORY_REPAIR_STEPS_REMAINING, _SINGLE_BLOCK_REMASK_STEPS
    global _SINGLE_BLOCK_STALL_SIGNATURE, _SINGLE_BLOCK_STALL_COUNT
    global _LAST_HISTORY_ROLLBACK_OUTPUT_TOKENS
    global _LAST_GAP_REMASK_ANALYSIS_LOGITS, _LAST_GAP_REMASK_ANALYSIS_MASK
    _STEP_DEBUG_COUNTER = 0
    _HISTORY_ROLLBACK_COOLDOWN = 0
    _HISTORY_ROLLBACK_ACTIVE = 0
    _HISTORY_REPAIR_STEPS_REMAINING = 0
    _SINGLE_BLOCK_REMASK_STEPS = 0
    _SINGLE_BLOCK_STALL_SIGNATURE = None
    _SINGLE_BLOCK_STALL_COUNT = 0
    _LAST_HISTORY_ROLLBACK_OUTPUT_TOKENS = 0
    _LAST_GAP_REMASK_ANALYSIS_LOGITS = None
    _LAST_GAP_REMASK_ANALYSIS_MASK = None
    _REMASK_TRACE = dict(
        steps_with_remask=0,
        total_remasked_tokens=0,
        remasked_tokens_per_step=[],
        total_eligible_blocks=0,
        eligible_blocks_per_step=[],
        eligible_unique_blocks_per_step=[],
        eligible_block_ids_per_step=[],
        dllm_masked_tokens=0,
        dllm_unmasked_tokens=0,
        dllm_cached_tokens=0,
        editable_visible_tokens=0,
        editable_visible_tokens_per_step=[],
        max_remask_prob=0.0,
        mean_eligible_remask_prob=0.0,
        eligible_prob_samples=0,
        gap_logits_missing_steps=0,
        gap_logits_shape_mismatch_steps=0,
        pre_unmasked_blocks_total=0,
        pre_unmasked_blocks_per_step=[],
        get_logits_hook_steps=0,
        gap_logits_set_steps=0,
        history_rollback_events=0,
        history_rollback_tokens=0,
        history_rollback_window_tokens=[],
        last_history_rollback_output_tokens=0,
        selected_positions_per_step=[],
        selected_blocks_per_step=[],
        aux_analysis_runs=0,
        aux_analysis_selected_tokens=0,
        aux_analysis_selected_blocks_per_step=[],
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
    eligible_tokens = int(eligible.sum().item())
    _REMASK_TRACE['total_eligible_blocks'] += eligible_tokens
    _REMASK_TRACE['eligible_blocks_per_step'].append(eligible_tokens)
    if eligible_tokens <= 0:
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


def _record_dllm_mask_counts(dllm_mask: torch.Tensor, editable_visible: torch.Tensor):
    _REMASK_TRACE['dllm_masked_tokens'] += int(dllm_mask.eq(0).sum().item())
    _REMASK_TRACE['dllm_unmasked_tokens'] += int(dllm_mask.eq(1).sum().item())
    _REMASK_TRACE['dllm_cached_tokens'] += int(dllm_mask.eq(2).sum().item())
    editable_count = int(editable_visible.sum().item())
    _REMASK_TRACE['editable_visible_tokens'] += editable_count
    _REMASK_TRACE['editable_visible_tokens_per_step'].append(editable_count)


def _record_history_rollback(num_tokens: int):
    if num_tokens <= 0:
        return
    _REMASK_TRACE['history_rollback_events'] += 1
    _REMASK_TRACE['history_rollback_tokens'] += int(num_tokens)
    _REMASK_TRACE['history_rollback_window_tokens'].append(int(num_tokens))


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


def _desired_remask_window_tokens(seq_length=None, available=None):
    if os.getenv('SDAR_ENABLE_REMASK', '1').strip().lower() not in {'1', 'true', 'yes', 'on'}:
        return 0
    if os.getenv('SDAR_ENABLE_HISTORY_ROLLBACK', '0').strip().lower() in {'1', 'true', 'yes', 'on'}:
        return 0
    block_length = _int_env_any(['SDAR_BLOCK_LENGTH'], 4)
    commit_window_blocks = _int_env_any(
        ['SDAR_LMDEPLOY_COMMIT_WINDOW_BLOCKS', 'SDAR_COMMIT_WINDOW_BLOCKS'],
        1,
    )
    commit_budget_tokens = _int_env_any(
        ['SDAR_LMDEPLOY_COMMIT_BUDGET_TOKENS', 'SDAR_COMMIT_BUDGET_TOKENS'],
        block_length,
    )
    target = max(block_length, int(commit_window_blocks) * block_length)
    target = min(target, max(block_length, int(commit_budget_tokens)))
    if seq_length is not None:
        target = min(target, int(seq_length))
    if available is not None:
        target = min(target, int(available))
    target = max(block_length, int(target))
    return target


def _aux_analysis_enabled() -> bool:
    value = os.getenv('SDAR_LMDEPLOY_AUX_MULTIBLOCK_ANALYSIS', '')
    if value:
        return value.strip().lower() in {'1', 'true', 'yes', 'on'}
    repair_window_blocks = _int_env_any(
        ['SDAR_LMDEPLOY_REPAIR_WINDOW_BLOCKS', 'SDAR_REPAIR_WINDOW_BLOCKS'],
        1,
    )
    return repair_window_blocks > 1


def _load_aux_analysis_model():
    global _AUX_ANALYSIS_MODEL, _AUX_ANALYSIS_MODEL_DEVICE
    global _AUX_ANALYSIS_MODEL_LOAD_FAILED, _AUX_ANALYSIS_MODEL_ERROR
    if _AUX_ANALYSIS_MODEL is not None:
        return _AUX_ANALYSIS_MODEL, _AUX_ANALYSIS_MODEL_DEVICE
    if _AUX_ANALYSIS_MODEL_LOAD_FAILED:
        return None, None

    model_path = (
        os.getenv('SDAR_LMDEPLOY_MODEL_PATH', '').strip()
        or os.getenv('SDAR_MODEL_PATH', '').strip()
    )
    if not model_path:
        _AUX_ANALYSIS_MODEL_LOAD_FAILED = True
        _AUX_ANALYSIS_MODEL_ERROR = 'missing_model_path'
        return None, None

    try:
        from transformers import AutoModelForCausalLM

        # Keep auxiliary analysis completely off the LMDeploy runtime GPU path.
        # The runtime is sensitive to memory pressure and extra CUDA modules.
        device = torch.device('cpu')
        dtype = torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        model.to(device=device)
        model.eval()
        _AUX_ANALYSIS_MODEL = model
        _AUX_ANALYSIS_MODEL_DEVICE = device
        return _AUX_ANALYSIS_MODEL, _AUX_ANALYSIS_MODEL_DEVICE
    except Exception as exc:
        _AUX_ANALYSIS_MODEL_LOAD_FAILED = True
        _AUX_ANALYSIS_MODEL_ERROR = f'{type(exc).__name__}: {exc}'
        return None, None


def _run_auxiliary_multiblock_analysis(
    token_ids,
    dllm_mask,
    *,
    window_start: int,
):
    model, device = _load_aux_analysis_model()
    if model is None or device is None:
        return None

    mask_token_id = int(getattr(model.config, 'mask_token_id', -1))
    if mask_token_id < 0:
        return None

    token_ids = torch.as_tensor(token_ids, device=device, dtype=torch.long)
    dllm_mask = torch.as_tensor(dllm_mask, device=device, dtype=torch.long)
    if token_ids.numel() <= 0 or token_ids.numel() != dllm_mask.numel():
        return None

    input_ids = token_ids.clone().unsqueeze(0)
    masked_positions = dllm_mask.eq(0)
    if masked_positions.any():
        input_ids[0, masked_positions] = mask_token_id
    position_ids = torch.arange(
        int(window_start),
        int(window_start) + int(token_ids.numel()),
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)

    try:
        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
                logits_to_keep=0,
            )
            hidden_states = outputs.hidden_states[-1]
            scores = model.gap_remask_head(hidden_states).squeeze(0).squeeze(-1).float()
    except Exception as exc:
        global _AUX_ANALYSIS_MODEL_ERROR
        _AUX_ANALYSIS_MODEL_ERROR = f'{type(exc).__name__}: {exc}'
        return None

    return scores.detach().cpu()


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
        global _GAP_REMASK_HEAD_LOADED
        if _load_gap_remask_head_from_checkpoint(self.gap_remask_head):
            _GAP_REMASK_HEAD_LOADED = True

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
                _write_head_load_marker(name)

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


def _patch_base_model_agent():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    if getattr(BaseModelAgent, '_sdar_gap_remask_analysis_patched', False):
        return

    original_postprocess_forward_output = BaseModelAgent._postprocess_forward_output

    def _postprocess_forward_output(self, output: dict, inputs):
        global _LAST_GAP_REMASK_ANALYSIS_LOGITS
        _LAST_GAP_REMASK_ANALYSIS_LOGITS = None
        hidden_states = output.get('hidden_states', None)
        seq_length = output.get('seq_length', inputs.seq_length)
        if (
            hidden_states is not None
            and len(seq_length) == 1
            and hasattr(self.patched_model, 'get_gap_remask_logits')
        ):
            full_hidden = hidden_states[0]
            desired = _desired_remask_window_tokens(
                seq_length=int(seq_length[-1].item()),
                available=int(full_hidden.size(0)),
            )
            if desired > 0 and int(full_hidden.size(0)) >= desired:
                analysis_hidden = full_hidden[-desired:]
                try:
                    _LAST_GAP_REMASK_ANALYSIS_LOGITS = self.patched_model.get_gap_remask_logits(
                        analysis_hidden
                    ).reshape(-1).float()
                except Exception:
                    _LAST_GAP_REMASK_ANALYSIS_LOGITS = None
        return original_postprocess_forward_output(self, output, inputs)

    BaseModelAgent._postprocess_forward_output = _postprocess_forward_output
    BaseModelAgent._sdar_gap_remask_analysis_patched = True


def _patch_dllm_model_agent_strategy():
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.strategies.dllm.model_agent import (
        DLLMModelAgentStrategy,
        DLLMStoppingCriteria,
    )

    if getattr(DLLMModelAgentStrategy, '_sdar_gap_remask_patched', False):
        return

    original_slice_outputs = DLLMModelAgentStrategy.slice_outputs
    original_slice_extra_inputs = DLLMModelAgentStrategy.slice_extra_inputs
    original_post_sampling = DLLMModelAgentStrategy.post_sampling
    original_stopping_step = DLLMStoppingCriteria.step
    original_post_sampling_params = inspect.signature(original_post_sampling).parameters
    supports_gap_remask_logits = 'gap_remask_logits' in original_post_sampling_params
    supports_post_sampling_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in original_post_sampling_params.values()
    )

    def slice_outputs(self, inputs, seq_length):
        force_tokens = int(_FORCE_FULL_WINDOW_TOKENS or 0)
        if force_tokens > 0 and len(seq_length) == 1 and inputs.size(0) >= force_tokens:
            return inputs[-force_tokens:]
        return original_slice_outputs(self, inputs, seq_length)

    def slice_extra_inputs(self, extra_inputs, model_inputs, model_outputs, **kwargs):
        global _LAST_GAP_REMASK_ANALYSIS_MASK
        _LAST_GAP_REMASK_ANALYSIS_MASK = None
        desired = _desired_remask_window_tokens(
            seq_length=int(model_inputs.seq_length[-1].item()) if len(model_inputs.seq_length) == 1 else None,
            available=int(extra_inputs.dllm_mask.numel()) if getattr(extra_inputs, 'dllm_mask', None) is not None else None,
        )
        if (
            desired > 0
            and len(model_inputs.seq_length) == 1
            and getattr(extra_inputs, 'dllm_mask', None) is not None
            and int(extra_inputs.dllm_mask.numel()) >= desired
        ):
            _LAST_GAP_REMASK_ANALYSIS_MASK = extra_inputs.dllm_mask[-desired:].clone()
        force_tokens = int(_FORCE_FULL_WINDOW_TOKENS or 0)
        if (
            force_tokens > 0
            and len(model_inputs.seq_length) == 1
            and int(extra_inputs.dllm_mask.numel()) >= force_tokens
        ):
            dllm_mask = extra_inputs.dllm_mask[-force_tokens:]
            return extra_inputs.__class__(dllm_mask=dllm_mask)
        return original_slice_extra_inputs(
            self, extra_inputs, model_inputs, model_outputs, **kwargs
        )

    def post_sampling(self, inputs, logits, next_token_ids, extra_inputs, gap_remask_logits=None, **kwargs):
        global _LAST_GAP_REMASK_LOGITS
        global _LAST_GAP_REMASK_ANALYSIS_LOGITS, _LAST_GAP_REMASK_ANALYSIS_MASK
        global _HISTORY_ROLLBACK_COOLDOWN, _HISTORY_ROLLBACK_ACTIVE
        global _HISTORY_REPAIR_STEPS_REMAINING
        global _SINGLE_BLOCK_REMASK_STEPS
        global _SINGLE_BLOCK_STALL_SIGNATURE, _SINGLE_BLOCK_STALL_COUNT

        gap_logits = gap_remask_logits
        if gap_logits is None:
            gap_logits = _LAST_GAP_REMASK_LOGITS
        _LAST_GAP_REMASK_LOGITS = None
        analysis_gap_logits = _LAST_GAP_REMASK_ANALYSIS_LOGITS
        analysis_dllm_mask = _LAST_GAP_REMASK_ANALYSIS_MASK
        _LAST_GAP_REMASK_ANALYSIS_LOGITS = None
        _LAST_GAP_REMASK_ANALYSIS_MASK = None
        _REMASK_TRACE['get_logits_hook_steps'] += 1

        if gap_logits is None or extra_inputs is None or getattr(extra_inputs, 'dllm_mask', None) is None:
            debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
            if debug_flag in {'1', 'true', 'yes', 'on'}:
                _append_step_trace(
                    dict(
                        event='pre_original_skip',
                        reason='missing_gap_logits_or_dllm_mask',
                        gap_logits_shape=_tensor_shape(gap_logits),
                        logits_shape=_tensor_shape(logits),
                        next_token_ids_shape=_tensor_shape(next_token_ids),
                        dllm_mask_shape=_tensor_shape(getattr(extra_inputs, 'dllm_mask', None) if extra_inputs is not None else None),
                        input_ids_shape=_tensor_shape(getattr(inputs, 'input_ids', None)),
                        seq_length_shape=_tensor_shape(getattr(inputs, 'seq_length', None)),
                        seq_length_preview=_tensor_preview(getattr(inputs, 'seq_length', None)),
                    )
                )
            return original_post_sampling(self, inputs, logits, next_token_ids, extra_inputs)

        pre_dllm_mask = extra_inputs.dllm_mask
        debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
        if debug_flag in {'1', 'true', 'yes', 'on'}:
            _append_step_trace(
                dict(
                    event='pre_original',
                    gap_logits_shape=_tensor_shape(gap_logits),
                    logits_shape=_tensor_shape(logits),
                    next_token_ids_shape=_tensor_shape(next_token_ids),
                    dllm_mask_shape=_tensor_shape(pre_dllm_mask),
                    dllm_mask_preview=_tensor_preview(pre_dllm_mask),
                    input_ids_shape=_tensor_shape(getattr(inputs, 'input_ids', None)),
                    position_ids_shape=_tensor_shape(getattr(inputs, 'position_ids', None)),
                    seq_length_shape=_tensor_shape(getattr(inputs, 'seq_length', None)),
                    seq_length_preview=_tensor_preview(getattr(inputs, 'seq_length', None)),
                )
            )

        original_kwargs = {}
        if supports_gap_remask_logits:
            original_kwargs['gap_remask_logits'] = gap_logits
        if supports_post_sampling_kwargs and kwargs:
            original_kwargs.update(kwargs)
        next_token_ids, extra_inputs = original_post_sampling(
            self,
            inputs,
            logits,
            next_token_ids,
            extra_inputs,
            **original_kwargs,
        )

        if extra_inputs is None or getattr(extra_inputs, 'dllm_mask', None) is None:
            return next_token_ids, extra_inputs

        try:
            dllm_mask = pre_dllm_mask
            if dllm_mask is None or dllm_mask.numel() <= 0:
                return next_token_ids, extra_inputs
            remask_analysis_mask = dllm_mask
            remask_analysis_logits = gap_logits
            if (
                analysis_gap_logits is not None
                and analysis_dllm_mask is not None
                and int(analysis_gap_logits.numel()) == int(analysis_dllm_mask.numel())
            ):
                remask_analysis_logits = analysis_gap_logits.reshape(-1)
                remask_analysis_mask = analysis_dllm_mask

            input_ids = inputs.input_ids
            input_ids = self.slice_outputs(input_ids.flatten(), inputs.seq_length)
            position_ids = getattr(inputs, 'position_ids', None)
            if position_ids is not None:
                position_ids = self.slice_outputs(position_ids.flatten(), inputs.seq_length)
            else:
                history_lengths = getattr(inputs, 'history_lengths', None)
                seq_lengths = getattr(inputs, 'seq_length', None)
                if (
                    history_lengths is not None
                    and seq_lengths is not None
                    and len(history_lengths) == len(seq_lengths)
                    and len(history_lengths) == 1
                ):
                    end = int(history_lengths[0].item()) + int(seq_lengths[0].item())
                    analysis_len = int(remask_analysis_mask.numel())
                    start = max(0, end - analysis_len)
                    position_ids = torch.arange(
                        start,
                        end,
                        device=remask_analysis_mask.device,
                        dtype=torch.long,
                    )
                else:
                    position_ids = torch.arange(
                        remask_analysis_mask.numel(),
                        device=remask_analysis_mask.device,
                        dtype=torch.long,
                    )

            if remask_analysis_logits.numel() != remask_analysis_mask.numel():
                _REMASK_TRACE['gap_logits_shape_mismatch_steps'] += 1
                return next_token_ids, extra_inputs
            remask_analysis_logits = remask_analysis_logits.reshape(-1)

            remask_threshold = _float_env_any(
                ['SDAR_LMDEPLOY_REPAIR_THRESHOLD', 'SDAR_REMASK_THRESHOLD'],
                0.5,
            )
            repair_window_blocks = _int_env_any(
                ['SDAR_LMDEPLOY_REPAIR_WINDOW_BLOCKS', 'SDAR_REPAIR_WINDOW_BLOCKS'],
                1,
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
            max_single_block_remask_steps = _int_env_any(
                [
                    'SDAR_LMDEPLOY_MAX_SINGLE_BLOCK_REMASK_STEPS',
                    'SDAR_MAX_SINGLE_BLOCK_REMASK_STEPS',
                ],
                1,
            )
            effective_runtime = _effective_remask_runtime(
                remask_threshold=remask_threshold,
                max_repair_tokens=max_repair_tokens,
                net_growth_tokens=net_growth_tokens,
                max_single_block_remask_steps=max_single_block_remask_steps,
            )
            remask_threshold = effective_runtime['remask_threshold']
            max_repair_tokens = effective_runtime['max_repair_tokens']
            net_growth_tokens = effective_runtime['net_growth_tokens']
            max_single_block_remask_steps = effective_runtime[
                'max_single_block_remask_steps'
            ]
            history_rollback_enabled = os.getenv(
                'SDAR_ENABLE_HISTORY_ROLLBACK',
                '0',
            ).strip().lower() in {'1', 'true', 'yes', 'on'}

            active_window_tokens = int(remask_analysis_mask.numel())
            if (
                history_rollback_enabled
                and repair_window_blocks > 1
                and active_window_tokens <= int(self.block_size)
            ):
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='remask_skip',
                            reason='single_block_window',
                            repair_window_blocks=repair_window_blocks,
                            active_window_tokens=active_window_tokens,
                            block_size=int(self.block_size),
                        )
                    )
                return next_token_ids, extra_inputs
            if (
                history_rollback_enabled
                and repair_window_blocks > 1
                and _HISTORY_REPAIR_STEPS_REMAINING <= 0
            ):
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='remask_skip',
                            reason='repair_budget_exhausted',
                            repair_window_blocks=repair_window_blocks,
                            active_window_tokens=active_window_tokens,
                            repair_steps_remaining=_HISTORY_REPAIR_STEPS_REMAINING,
                        )
                    )
                return next_token_ids, extra_inputs
            if (
                not history_rollback_enabled
                and max_single_block_remask_steps >= 0
                and _SINGLE_BLOCK_REMASK_STEPS >= max_single_block_remask_steps
            ):
                stall_signature = tuple(int(x) for x in dllm_mask.detach().cpu().tolist())
                if stall_signature == _SINGLE_BLOCK_STALL_SIGNATURE:
                    _SINGLE_BLOCK_STALL_COUNT += 1
                else:
                    _SINGLE_BLOCK_STALL_SIGNATURE = stall_signature
                    _SINGLE_BLOCK_STALL_COUNT = 1
                max_single_block_stall_steps = _int_env_any(
                    [
                        'SDAR_LMDEPLOY_MAX_SINGLE_BLOCK_STALL_STEPS',
                        'SDAR_MAX_SINGLE_BLOCK_STALL_STEPS',
                    ],
                    32,
                )
                if (
                    _SINGLE_BLOCK_STALL_COUNT >= max_single_block_stall_steps
                    and int(dllm_mask.eq(consts.DLLM_UNMASKED).sum().item()) > 0
                ):
                    dllm_mask = dllm_mask.clone()
                    dllm_mask[dllm_mask == consts.DLLM_UNMASKED] = consts.DLLM_CACHED
                    extra_inputs.dllm_mask = dllm_mask
                    _SINGLE_BLOCK_STALL_COUNT = 0
                    if debug_flag in {'1', 'true', 'yes', 'on'}:
                        _append_step_trace(
                            dict(
                                event='force_commit_stalled_block',
                                reason='single_block_stall',
                                stall_signature=list(stall_signature),
                                max_single_block_stall_steps=max_single_block_stall_steps,
                                dllm_mask_shape=_tensor_shape(dllm_mask),
                                dllm_masked_tokens=int(dllm_mask.eq(consts.DLLM_MASKED).sum().item()),
                                dllm_unmasked_tokens=int(dllm_mask.eq(consts.DLLM_UNMASKED).sum().item()),
                                dllm_cached_tokens=int(dllm_mask.eq(consts.DLLM_CACHED).sum().item()),
                            )
                        )
                    return next_token_ids, extra_inputs
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='remask_skip',
                            reason='single_block_budget_exhausted',
                            max_single_block_remask_steps=max_single_block_remask_steps,
                            used_single_block_remask_steps=_SINGLE_BLOCK_REMASK_STEPS,
                        )
                    )
                return next_token_ids, extra_inputs
            _SINGLE_BLOCK_STALL_SIGNATURE = None
            _SINGLE_BLOCK_STALL_COUNT = 0

            block_length = int(self.block_size)
            current_blocks = torch.div(position_ids, block_length, rounding_mode='floor')
            remask_probs = torch.sigmoid(remask_analysis_logits.float())
            editable_visible = (remask_analysis_mask == consts.DLLM_UNMASKED) | (remask_analysis_mask == consts.DLLM_CACHED)
            _record_dllm_mask_counts(remask_analysis_mask, editable_visible)
            content_eligible = torch.ones_like(editable_visible, dtype=torch.bool)
            flat_next_token_ids = next_token_ids.reshape(-1) if next_token_ids is not None else None
            if (
                flat_next_token_ids is not None
                and int(flat_next_token_ids.numel()) == int(position_ids.numel())
            ):
                content_eligible = _eligible_content_mask(
                    _tensor_list(flat_next_token_ids) or [],
                    device=editable_visible.device,
                )
            elif (
                input_ids is not None
                and int(input_ids.numel()) == int(position_ids.numel())
            ):
                content_eligible = _eligible_content_mask(
                    _tensor_list(input_ids) or [],
                    device=editable_visible.device,
                )

            eligible = (
                editable_visible
                & content_eligible
                & (current_blocks >= repair_start_block)
            )
            _record_pre_step_state(eligible, True)
            _record_gap_probe(eligible, remask_probs)
            eligible_blocks = torch.unique(current_blocks[eligible]) if eligible.any() else current_blocks.new_empty((0,))
            _REMASK_TRACE.setdefault('eligible_unique_blocks_per_step', []).append(
                int(eligible_blocks.numel())
            )
            _REMASK_TRACE.setdefault('eligible_block_ids_per_step', []).append(
                eligible_blocks.tolist()
            )

            candidate_mask = eligible & (remask_probs >= remask_threshold)
            if candidate_mask.sum().item() <= 0:
                return next_token_ids, extra_inputs

            candidate_indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
            budget = max(0, int(max_repair_tokens) - int(net_growth_tokens))
            selected_local = _sample_or_topk(remask_probs[candidate_indices], budget, policy_temperature)
            if selected_local.numel() <= 0:
                return next_token_ids, extra_inputs

            selected_indices = candidate_indices[selected_local]
            selected_positions = position_ids[selected_indices]
            selected_blocks = current_blocks[selected_indices]
            runtime_len = int(dllm_mask.numel())
            analysis_len = int(remask_analysis_mask.numel())
            runtime_start = max(0, analysis_len - runtime_len)
            runtime_selected = selected_indices[selected_indices >= runtime_start] - runtime_start
            remask_mask = torch.zeros_like(dllm_mask, dtype=torch.bool)
            if runtime_selected.numel() > 0:
                remask_mask[runtime_selected] = True
                _record_remask(remask_mask)

                dllm_mask = dllm_mask.clone()
                dllm_mask[remask_mask] = consts.DLLM_MASKED
                extra_inputs.dllm_mask = dllm_mask
            _REMASK_TRACE['gap_logits_set_steps'] += 1
            _REMASK_TRACE.setdefault('selected_positions_per_step', []).append(
                selected_positions.tolist()
            )
            _REMASK_TRACE.setdefault('selected_blocks_per_step', []).append(
                selected_blocks.tolist()
            )
            if repair_window_blocks > 1:
                _HISTORY_REPAIR_STEPS_REMAINING = max(0, _HISTORY_REPAIR_STEPS_REMAINING - 1)
            if not history_rollback_enabled and runtime_selected.numel() > 0:
                _SINGLE_BLOCK_REMASK_STEPS += 1

            debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
            if debug_flag in {'1', 'true', 'yes', 'on'}:
                global _STEP_DEBUG_COUNTER
                _STEP_DEBUG_COUNTER += 1
                selected_token_ids = None
                candidate_token_ids = None
                if input_ids is not None and int(input_ids.numel()) == int(remask_analysis_mask.numel()):
                    selected_token_ids = _tensor_list(input_ids[selected_indices])
                    candidate_token_ids = _tensor_list(input_ids[candidate_indices])
                selected_next_token_ids = None
                candidate_next_token_ids = None
                if (
                    flat_next_token_ids is not None
                    and int(flat_next_token_ids.numel()) == int(remask_analysis_mask.numel())
                ):
                    selected_next_token_ids = _tensor_list(flat_next_token_ids[selected_indices])
                    candidate_next_token_ids = _tensor_list(flat_next_token_ids[candidate_indices])
                context_source_token_ids = None
                if (
                    flat_next_token_ids is not None
                    and int(flat_next_token_ids.numel()) == int(position_ids.numel())
                ):
                    context_source_token_ids = _tensor_list(flat_next_token_ids)
                elif (
                    input_ids is not None
                    and int(input_ids.numel()) == int(position_ids.numel())
                ):
                    context_source_token_ids = _tensor_list(input_ids)
                selected_contexts = _selected_token_contexts(
                    context_source_token_ids,
                    position_ids,
                    selected_indices,
                    radius=_int_env_any(
                        [
                            'SDAR_LMDEPLOY_REMASK_CONTEXT_RADIUS',
                            'SDAR_REMASK_CONTEXT_RADIUS',
                        ],
                        4,
                    ),
                )
                _append_step_trace(
                    dict(
                        step=_STEP_DEBUG_COUNTER,
                        event='runtime_remask',
                        easy_trigger=effective_runtime['easy_trigger'],
                        threshold_delta=effective_runtime['threshold_delta'],
                        repair_bonus=effective_runtime['repair_bonus'],
                        step_bonus=effective_runtime['step_bonus'],
                        remask_threshold=remask_threshold,
                        repair_start_block=repair_start_block,
                        max_repair_tokens=max_repair_tokens,
                        net_growth_tokens=net_growth_tokens,
                        policy_temperature=policy_temperature,
                        candidate_count=int(candidate_indices.numel()),
                        candidate_positions=_tensor_list(position_ids[candidate_indices]),
                        candidate_blocks=_tensor_list(current_blocks[candidate_indices]),
                        candidate_token_ids=candidate_token_ids,
                        candidate_next_token_ids=candidate_next_token_ids,
                        candidate_logits=_tensor_list(remask_analysis_logits[candidate_indices].float()),
                        candidate_probs=_tensor_list(remask_probs[candidate_indices].float()),
                        selected_count=int(selected_indices.numel()),
                        selected_positions=selected_positions.tolist(),
                        selected_blocks=selected_blocks.tolist(),
                        selected_token_ids=selected_token_ids,
                        selected_next_token_ids=selected_next_token_ids,
                        selected_logits=_tensor_list(remask_analysis_logits[selected_indices].float()),
                        selected_probs=_tensor_list(remask_probs[selected_indices].float()),
                        selected_contexts=selected_contexts,
                        dllm_mask_shape=_tensor_shape(dllm_mask),
                        gap_logits_shape=_tensor_shape(remask_analysis_logits),
                        dllm_masked_tokens=int(dllm_mask.eq(consts.DLLM_MASKED).sum().item()),
                        dllm_unmasked_tokens=int(dllm_mask.eq(consts.DLLM_UNMASKED).sum().item()),
                        dllm_cached_tokens=int(dllm_mask.eq(consts.DLLM_CACHED).sum().item()),
                        editable_visible_tokens=int(editable_visible.sum().item()),
                        eligible_tokens=int(eligible.sum().item()),
                        runtime_selected_count=int(runtime_selected.numel()),
                    )
                )
        except Exception:
            return next_token_ids, extra_inputs

        return next_token_ids, extra_inputs

    def stopping_step(self, token_ids, stop_words, inputs=None, extra_inputs=None):
        force_tokens = int(_FORCE_FULL_WINDOW_TOKENS or 0)
        if (
            force_tokens > 0
            and token_ids is not None
            and int(token_ids.numel()) > 0
            and int(token_ids.numel()) > 4
            and extra_inputs is not None
            and getattr(extra_inputs, 'dllm_mask', None) is not None
        ):
            block_size = int(extra_inputs.dllm_mask.numel())
            if inputs is not None and getattr(inputs, 'seq_length', None) is not None:
                block_size = min(block_size, int(inputs.seq_length[-1].item()))
            block_size = min(block_size, int(token_ids.numel()), 4)
            tail_token_ids = token_ids[-block_size:]
            tail_mask = extra_inputs.dllm_mask[-block_size:]
            tail_extra_inputs = extra_inputs.__class__(dllm_mask=tail_mask)
            return original_stopping_step(
                self,
                tail_token_ids,
                stop_words,
                inputs=inputs,
                extra_inputs=tail_extra_inputs,
            )
        return original_stopping_step(
            self,
            token_ids,
            stop_words,
            inputs=inputs,
            extra_inputs=extra_inputs,
        )

    DLLMModelAgentStrategy.slice_outputs = slice_outputs
    DLLMModelAgentStrategy.slice_extra_inputs = slice_extra_inputs
    DLLMModelAgentStrategy.post_sampling = post_sampling
    DLLMStoppingCriteria.step = stopping_step
    DLLMModelAgentStrategy._sdar_gap_remask_patched = True


def _patch_dllm_sequence_strategy():
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.messages import MessageStatus
    from lmdeploy.pytorch.strategies.dllm.sequence import DLLMSequenceStrategy

    if getattr(DLLMSequenceStrategy, '_sdar_gap_remask_patched', False):
        return

    original_update_running = DLLMSequenceStrategy.update_running

    def update_running(self, running, batched_outputs, model_inputs, delta, **kwargs):
        global _HISTORY_ROLLBACK_COOLDOWN, _HISTORY_ROLLBACK_ACTIVE
        global _HISTORY_REPAIR_STEPS_REMAINING
        global _FORCE_FULL_WINDOW_TOKENS
        global _LAST_HISTORY_ROLLBACK_OUTPUT_TOKENS
        debug_flag = os.getenv('SDAR_LMDEPLOY_GAP_REMASK_DEBUG', '').strip().lower()
        batch_size = len(running)
        response_trim_by_session = {}
        if batched_outputs is not None:
            stopped = getattr(batched_outputs, 'stopped', None)
            if stopped is not None and stopped.numel() < batch_size:
                padded = stopped.new_zeros((batch_size,), dtype=stopped.dtype)
                if stopped.numel() > 0:
                    padded[:stopped.numel()] = stopped.reshape(-1)
                batched_outputs.stopped = padded
            stop_pos = getattr(batched_outputs, 'stop_pos', None)
            if stop_pos is not None and stop_pos.numel() < batch_size:
                padded = stop_pos.new_zeros((batch_size,), dtype=stop_pos.dtype)
                if stop_pos.numel() > 0:
                    padded[:stop_pos.numel()] = stop_pos.reshape(-1)
                batched_outputs.stop_pos = padded

        if len(running) == 1 and batched_outputs is not None and batched_outputs.extra_outputs is not None:
            msg = running[0]
            target_window = int(
                _PENDING_PREFILL_WINDOW_BY_SESSION.get(
                    int(getattr(msg, 'session_id', -1)),
                    0,
                )
                or 0
            )
            if target_window > 0:
                next_token_ids = batched_outputs.next_token_ids
                dllm_mask = getattr(batched_outputs.extra_outputs, 'dllm_mask', None)
                emitted_tokens = int(next_token_ids.numel()) if next_token_ids is not None else 0
                emitted_mask = int(dllm_mask.numel()) if dllm_mask is not None else 0
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='pending_prefill_window',
                            target_window=target_window,
                            emitted_tokens=emitted_tokens,
                            emitted_mask=emitted_mask,
                            num_token_ids=int(getattr(msg, 'num_token_ids', 0)),
                            num_history_ids=int(getattr(msg, 'num_history_ids', 0)),
                            num_all_ids=int(getattr(msg, 'num_all_ids', 0)),
                        )
                    )
                if emitted_tokens > 0 and emitted_mask > 0 and emitted_tokens < target_window:
                    prefix_len = target_window - emitted_tokens
                    prefix_token_ids = torch.as_tensor(
                        msg.token_ids[:prefix_len],
                        device=next_token_ids.device,
                        dtype=next_token_ids.dtype,
                    )
                    prefix_dllm_mask = torch.as_tensor(
                        msg.dllm_mask[:prefix_len],
                        device=dllm_mask.device,
                        dtype=dllm_mask.dtype,
                    )
                    batched_outputs.next_token_ids = torch.cat(
                        [prefix_token_ids, next_token_ids], dim=0
                    )
                    batched_outputs.extra_outputs.dllm_mask = torch.cat(
                        [prefix_dllm_mask, dllm_mask], dim=0
                    )
                    response_trim_by_session[int(getattr(msg, 'session_id', -1))] = int(
                        prefix_len
                    )
                    if debug_flag in {'1', 'true', 'yes', 'on'}:
                        _append_step_trace(
                            dict(
                                event='expand_prefill_response',
                                target_window=target_window,
                                emitted_tokens=emitted_tokens,
                                emitted_mask=emitted_mask,
                                prefix_len=prefix_len,
                                expanded_tokens=int(batched_outputs.next_token_ids.numel()),
                                expanded_mask=int(
                                    batched_outputs.extra_outputs.dllm_mask.numel()
                                ),
                            )
                        )

        original_update_running(self, running, batched_outputs, model_inputs, delta, **kwargs)
        if response_trim_by_session:
            for msg in running:
                session_id = int(getattr(msg, 'session_id', -1))
                trim_prefix = int(response_trim_by_session.get(session_id, 0))
                if trim_prefix <= 0:
                    continue
                current_new = int(getattr(msg, 'num_new_tokens', 0))
                if current_new <= trim_prefix:
                    continue
                msg.num_new_tokens = current_new - trim_prefix
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='trim_generated_prefix',
                            session_id=session_id,
                            trim_prefix=trim_prefix,
                            num_new_tokens_before=current_new,
                            num_new_tokens_after=int(getattr(msg, 'num_new_tokens', 0)),
                            num_valid_ids=int(getattr(msg, 'num_valid_ids', 0)),
                        )
                    )
        _FORCE_FULL_WINDOW_TOKENS = 0

        remask_enabled = os.getenv('SDAR_ENABLE_REMASK', '1').strip().lower() in {
            '1', 'true', 'yes', 'on'
        }
        if not remask_enabled:
            return

        repair_window_blocks = _int_env_any(
            ['SDAR_LMDEPLOY_REPAIR_WINDOW_BLOCKS', 'SDAR_REPAIR_WINDOW_BLOCKS'],
            1,
        )
        max_repair_tokens = _int_env_any(
            ['SDAR_LMDEPLOY_MAX_REPAIR_TOKENS', 'SDAR_MAX_REPAIR_TOKENS'],
            0,
        )
        max_history_rollbacks = _int_env_any(
            ['SDAR_LMDEPLOY_MAX_HISTORY_ROLLBACK_EVENTS', 'SDAR_MAX_HISTORY_ROLLBACK_EVENTS'],
            1,
        )
        if repair_window_blocks <= 1 or max_repair_tokens <= 0:
            return

        history_rollback_enabled = os.getenv(
            'SDAR_ENABLE_HISTORY_ROLLBACK',
            '0',
        ).strip().lower() in {'1', 'true', 'yes', 'on'}
        enable_aux_multiblock = (
            not history_rollback_enabled
            and _aux_analysis_enabled()
        )
        block_size = int(self.block_size)
        history_window_tokens = max(0, int(repair_window_blocks - 1)) * block_size
        for msg in running:
            session_id = int(getattr(msg, 'session_id', -1))
            if session_id in _PENDING_PREFILL_WINDOW_BY_SESSION:
                _PENDING_PREFILL_WINDOW_BY_SESSION.pop(session_id, None)
            if getattr(msg, 'status', None) != MessageStatus.RUNNING:
                continue
            num_valid_ids = int(getattr(msg, 'num_valid_ids', 0))
            num_new_tokens = int(getattr(msg, 'num_new_tokens', 0))
            num_history_ids = int(getattr(msg, 'num_history_ids', 0))
            num_all_ids = int(getattr(msg, 'num_all_ids', 0))
            output_start_pos = int(getattr(msg, 'output_start_pos', 0))
            if num_valid_ids <= 0 or num_history_ids <= 0:
                _HISTORY_ROLLBACK_ACTIVE = 0
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='history_rollback_skip',
                            reason='non_positive_runtime_state',
                            num_valid_ids=num_valid_ids,
                            num_new_tokens=num_new_tokens,
                            num_history_ids=num_history_ids,
                            num_all_ids=num_all_ids,
                            output_start_pos=output_start_pos,
                        )
                    )
                continue

            repair_start_block = _int_env_any(
                ['SDAR_LMDEPLOY_REPAIR_START_BLOCK', 'SDAR_REMASK_START_BLOCK'],
                0,
            )
            remask_threshold = _float_env_any(
                ['SDAR_LMDEPLOY_REPAIR_THRESHOLD', 'SDAR_REMASK_THRESHOLD'],
                0.5,
            )
            policy_temperature = _float_env_any(
                ['SDAR_LMDEPLOY_POLICY_TEMPERATURE', 'SDAR_POLICY_TEMPERATURE'],
                0.0,
            )
            prompt_floor = getattr(msg, '_sdar_gap_prompt_floor', None)
            if prompt_floor is None:
                estimated_prompt_floor = max(0, output_start_pos)
                if estimated_prompt_floor <= 0:
                    estimated_prompt_floor = max(0, num_valid_ids - num_history_ids)
                prompt_floor = min(num_history_ids, estimated_prompt_floor)
                msg._sdar_gap_prompt_floor = int(prompt_floor)
            else:
                prompt_floor = int(prompt_floor)

            aux_selected_positions = None
            aux_selected_blocks = None
            rollback_start = max(prompt_floor, num_history_ids - history_window_tokens)
            if enable_aux_multiblock:
                analysis_window_tokens = max(
                    block_size,
                    int(repair_window_blocks) * block_size,
                )
                analysis_start = max(prompt_floor, num_all_ids - analysis_window_tokens)
                analysis_token_ids = msg.all_ids[analysis_start:num_all_ids]
                analysis_dllm_mask = msg.all_dllm_mask[analysis_start:num_all_ids]
                analysis_scores = _run_auxiliary_multiblock_analysis(
                    analysis_token_ids,
                    analysis_dllm_mask,
                    window_start=analysis_start,
                )
                if (
                    analysis_scores is None
                    and debug_flag in {'1', 'true', 'yes', 'on'}
                ):
                    _append_step_trace(
                        dict(
                            event='aux_multiblock_analysis_skip',
                            reason='analysis_unavailable',
                            model_error=_AUX_ANALYSIS_MODEL_ERROR,
                            analysis_start=analysis_start,
                            analysis_end=num_all_ids,
                            analysis_tokens=int(len(analysis_token_ids)),
                        )
                    )
                if analysis_scores is not None and int(analysis_scores.numel()) == int(len(analysis_dllm_mask)):
                    _REMASK_TRACE['aux_analysis_runs'] += 1
                    positions = torch.arange(
                        analysis_start,
                        num_all_ids,
                        dtype=torch.long,
                    )
                    blocks = torch.div(positions, block_size, rounding_mode='floor')
                    editable_visible = torch.as_tensor(
                        analysis_dllm_mask != consts.DLLM_MASKED,
                        dtype=torch.bool,
                    )
                    content_eligible = _eligible_content_mask(
                        analysis_token_ids,
                        device=editable_visible.device,
                    )
                    old_history = positions < num_history_ids
                    eligible = (
                        editable_visible
                        & content_eligible
                        & old_history
                        & (blocks >= repair_start_block)
                    )
                    candidate_mask = eligible & (
                        torch.sigmoid(analysis_scores.float()) >= remask_threshold
                    )
                    if candidate_mask.any():
                        candidate_indices = torch.nonzero(
                            candidate_mask, as_tuple=False
                        ).flatten()
                        candidate_scores = analysis_scores[candidate_indices]
                        selected_local = _sample_or_topk(
                            candidate_scores,
                            int(max_repair_tokens),
                            float(policy_temperature),
                        )
                        if selected_local.numel() > 0:
                            selected_indices = candidate_indices[selected_local]
                            aux_selected_positions = positions[selected_indices]
                            aux_selected_blocks = blocks[selected_indices]
                            _REMASK_TRACE['aux_analysis_selected_tokens'] += int(
                                aux_selected_positions.numel()
                            )
                            _REMASK_TRACE.setdefault(
                                'aux_analysis_selected_blocks_per_step', []
                            ).append(aux_selected_blocks.tolist())
                            rollback_start = max(
                                prompt_floor,
                                int(aux_selected_blocks.min().item()) * block_size,
                            )
                            if debug_flag in {'1', 'true', 'yes', 'on'}:
                                _append_step_trace(
                                    dict(
                                        event='aux_multiblock_analysis',
                                        analysis_start=analysis_start,
                                        analysis_end=num_all_ids,
                                        analysis_tokens=int(len(analysis_token_ids)),
                                        eligible_tokens=int(eligible.sum().item()),
                                        candidate_count=int(candidate_indices.numel()),
                                        candidate_positions=_tensor_list(positions[candidate_indices]),
                                        candidate_blocks=_tensor_list(blocks[candidate_indices]),
                                        candidate_token_ids=[
                                            int(analysis_token_ids[int(i)])
                                            for i in candidate_indices.detach().cpu().tolist()
                                        ],
                                        candidate_logits=_tensor_list(analysis_scores[candidate_indices].float()),
                                        candidate_probs=_tensor_list(
                                            torch.sigmoid(analysis_scores[candidate_indices].float())
                                        ),
                                        selected_positions=aux_selected_positions.tolist(),
                                        selected_blocks=aux_selected_blocks.tolist(),
                                        selected_token_ids=[
                                            int(analysis_token_ids[int(i)])
                                            for i in selected_indices.detach().cpu().tolist()
                                        ],
                                        selected_logits=_tensor_list(analysis_scores[selected_indices].float()),
                                        selected_probs=_tensor_list(
                                            torch.sigmoid(analysis_scores[selected_indices].float())
                                        ),
                                        rollback_start=rollback_start,
                                        repair_start_block=repair_start_block,
                                        remask_threshold=remask_threshold,
                                    )
                                )

            if not history_rollback_enabled and aux_selected_positions is None:
                continue

            if rollback_start >= num_history_ids:
                _HISTORY_ROLLBACK_ACTIVE = 0
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='history_rollback_skip',
                            reason='no_history_window',
                            num_valid_ids=num_valid_ids,
                            num_new_tokens=num_new_tokens,
                            num_history_ids=num_history_ids,
                            num_all_ids=num_all_ids,
                            output_start_pos=output_start_pos,
                            prompt_floor=prompt_floor,
                            history_window_tokens=history_window_tokens,
                            rollback_start=rollback_start,
                        )
                    )
                continue

            if _REMASK_TRACE['history_rollback_events'] >= max_history_rollbacks:
                _HISTORY_ROLLBACK_ACTIVE = 0
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='history_rollback_skip',
                            reason='rollback_budget_exhausted',
                            num_valid_ids=num_valid_ids,
                            num_new_tokens=num_new_tokens,
                            num_history_ids=num_history_ids,
                            num_all_ids=num_all_ids,
                            output_start_pos=output_start_pos,
                            prompt_floor=prompt_floor,
                            history_window_tokens=history_window_tokens,
                            rollback_start=rollback_start,
                            max_history_rollbacks=max_history_rollbacks,
                            history_rollback_events=_REMASK_TRACE['history_rollback_events'],
                        )
                    )
                continue

            rollback_key = (num_history_ids, rollback_start, num_all_ids)
            if getattr(msg, '_sdar_gap_last_history_rollback', None) == rollback_key:
                if debug_flag in {'1', 'true', 'yes', 'on'}:
                    _append_step_trace(
                        dict(
                            event='history_rollback_skip',
                            reason='duplicate_state',
                            num_valid_ids=num_valid_ids,
                            num_new_tokens=num_new_tokens,
                            num_history_ids=num_history_ids,
                            num_all_ids=num_all_ids,
                            output_start_pos=output_start_pos,
                            prompt_floor=prompt_floor,
                            history_window_tokens=history_window_tokens,
                            rollback_start=rollback_start,
                        )
                    )
                continue

            old_history_ids = num_history_ids
            old_num_all_ids = num_all_ids
            old_num_new_tokens = num_new_tokens
            msg._num_valid_ids = min(
                int(getattr(msg, '_num_valid_ids', old_num_all_ids)),
                old_num_all_ids,
            )
            msg.num_new_tokens = old_num_new_tokens
            msg.set_step(rollback_start)
            reopen_mask = msg.history_dllm_mask[rollback_start:old_num_all_ids].copy()
            reopen_mask[reopen_mask == consts.DLLM_CACHED] = consts.DLLM_UNMASKED
            msg.history_dllm_mask[rollback_start:old_num_all_ids] = reopen_mask
            if aux_selected_positions is not None and aux_selected_positions.numel() > 0:
                msg.history_dllm_mask[
                    aux_selected_positions.detach().cpu().numpy()
                ] = consts.DLLM_MASKED
            msg._sdar_gap_last_history_rollback = rollback_key
            msg._sdar_gap_force_prefill = True
            _PENDING_PREFILL_WINDOW_BY_SESSION[int(getattr(msg, 'session_id', -1))] = int(
                old_num_all_ids - rollback_start
            )
            _HISTORY_ROLLBACK_COOLDOWN = max(_HISTORY_ROLLBACK_COOLDOWN, 1)
            _HISTORY_ROLLBACK_ACTIVE = 1
            _HISTORY_REPAIR_STEPS_REMAINING = max(
                1,
                _int_env_any(
                    [
                        'SDAR_LMDEPLOY_MAX_REMASK_STEPS_PER_ROLLBACK',
                        'SDAR_MAX_REMASK_STEPS_PER_ROLLBACK',
                    ],
                    1,
                ),
            )
            rollback_output_tokens = max(
                0,
                old_num_all_ids - max(rollback_start, output_start_pos),
            )
            _LAST_HISTORY_ROLLBACK_OUTPUT_TOKENS = int(rollback_output_tokens)
            _REMASK_TRACE['last_history_rollback_output_tokens'] = int(rollback_output_tokens)
            _record_history_rollback(old_num_all_ids - rollback_start)

            if debug_flag in {'1', 'true', 'yes', 'on'}:
                _append_step_trace(
                    dict(
                        event='history_rollback',
                        num_valid_ids=num_valid_ids,
                        num_new_tokens=num_new_tokens,
                        old_history_ids=old_history_ids,
                        new_history_ids=int(msg.num_history_ids),
                        num_all_ids=num_all_ids,
                        old_num_new_tokens=old_num_new_tokens,
                        new_num_new_tokens=int(getattr(msg, 'num_new_tokens', 0)),
                        reopen_end=old_num_all_ids,
                        reopened_tokens=old_num_all_ids - rollback_start,
                        output_start_pos=output_start_pos,
                        prompt_floor=prompt_floor,
                        history_window_tokens=history_window_tokens,
                        rollback_start=rollback_start,
                        rollback_tokens=old_num_all_ids - rollback_start,
                        rollback_output_tokens=rollback_output_tokens,
                        repair_window_blocks=repair_window_blocks,
                        repair_steps_remaining=_HISTORY_REPAIR_STEPS_REMAINING,
                    )
                )

    DLLMSequenceStrategy.update_running = update_running
    DLLMSequenceStrategy._sdar_gap_remask_patched = True


def _patch_engine_loop():
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop

    if getattr(EngineLoop, '_sdar_gap_remask_patched', False):
        return

    async def _main_loop_get_outputs(
        self,
        running,
        forward_inputs,
    ):
        """Process current outputs before prefetching the next step.

        The stock implementation prefetches and dispatches the next 4-token
        decode batch before `update_running()` can reopen a longer DLLM window.
        For history rollback that creates stale next-step inputs and causes the
        reopened sequence state to diverge from executor inputs.
        """
        model_inputs = forward_inputs['inputs']
        delta = forward_inputs['delta']
        self.inputs_maker.update_running_seqs(running, model_inputs)

        out = await self.executor.get_output_async()
        if out is not None:
            step_outputs = self._make_infer_outputs(
                out,
                running=running,
                model_inputs=model_inputs,
                delta=delta,
            )
            self.resp_queue.put_nowait(step_outputs)

        self.scheduler.collect_migration_done()
        forward_inputs, next_running = await self.inputs_maker.prefetch_next_inputs()
        return forward_inputs, next_running
    EngineLoop._main_loop_get_outputs = _main_loop_get_outputs
    EngineLoop._sdar_gap_remask_patched = True


def _patch_dllm_sequence_runtime():
    import numpy as np
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.strategies.dllm.sequence import SchedulerSequenceDLLM

    if getattr(SchedulerSequenceDLLM, '_sdar_gap_remask_runtime_patched', False):
        return

    original_update_token_ids_prefill = SchedulerSequenceDLLM._update_token_ids_prefill

    def _update_token_ids_prefill(self, token_ids: np.ndarray, dllm_mask: np.ndarray):
        dllm_block_length = self.dllm_block_length
        num_tokens = len(token_ids)
        if num_tokens <= dllm_block_length:
            return original_update_token_ids_prefill(self, token_ids, dllm_mask)

        num_history_ids = self.num_history_ids
        dllm_mask_token = self.dllm_mask_token

        token_ids = token_ids.copy()
        dllm_mask = dllm_mask.copy()
        token_ids[dllm_mask == consts.DLLM_MASKED] = dllm_mask_token

        window_end = num_history_ids + num_tokens
        self.history_cache[num_history_ids:window_end] = token_ids
        self.history_dllm_mask[num_history_ids:window_end] = dllm_mask

        prefix_end = window_end - dllm_block_length
        if prefix_end > num_history_ids:
            self.history_dllm_mask[num_history_ids:prefix_end] = consts.DLLM_CACHED

        self._num_history_ids = prefix_end
        self._num_token_ids = dllm_block_length

        last_mask = dllm_mask[-dllm_block_length:]
        is_unmasked = np.all(last_mask == consts.DLLM_UNMASKED)
        is_cached = np.all(last_mask == consts.DLLM_CACHED)

        if is_unmasked:
            num_new = dllm_block_length - self._num_valid_ids % dllm_block_length
            self._num_valid_ids += num_new
            self.num_new_tokens += num_new

        if is_cached:
            new_token_ids = np.full_like(
                token_ids,
                dllm_mask_token,
                shape=(dllm_block_length,),
            )
            new_dllm_mask = np.full_like(
                dllm_mask,
                consts.DLLM_MASKED,
                shape=(dllm_block_length,),
            )
            self.history_cache.append(new_token_ids)
            self.history_dllm_mask.append(new_dllm_mask)
            self._num_history_ids += self._num_token_ids
            self._num_token_ids = dllm_block_length

    SchedulerSequenceDLLM._update_token_ids_prefill = _update_token_ids_prefill
    SchedulerSequenceDLLM._sdar_gap_remask_runtime_patched = True


def _patch_inputs_maker():
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync

    if getattr(InputsMakerAsync, '_sdar_gap_remask_patched', False):
        return

    original_send_next_inputs_impl = InputsMakerAsync._send_next_inputs_impl

    async def _send_next_inputs_impl(self, prefill: bool = None, enable_empty: bool = False):
        global _FORCE_FULL_WINDOW_TOKENS
        force_prefill = [
            seq for seq in self.running_seqs
            if getattr(seq, '_sdar_gap_force_prefill', False)
        ]
        if force_prefill and self.config.role != 'prefill':
            delta, valid_seqs, invalid_seqs = self.create_model_inputs_delta_valid_only()
            self.running_seqs = valid_seqs
            self.to_evict_seqs = invalid_seqs
            if len(valid_seqs) == 0:
                return None, None

            inputs = self.create_model_inputs(valid_seqs, True)
            extra_inputs = self.model_agent_strategy.make_extra_inputs(valid_seqs, inputs)
            sampling_inputs = self.sampling_strategy.make_sampling_inputs(valid_seqs)
            stopping_criteria = self.model_agent_strategy.make_stopping_criteria(valid_seqs)
            return_logits = self.spec_decoding or any(
                seq.return_logits for seq in valid_seqs
            )
            return_routed_experts = any(
                seq.return_routed_experts for seq in valid_seqs
            )
            for seq in valid_seqs:
                session_id = int(getattr(seq, 'session_id', -1))
                _PENDING_PREFILL_WINDOW_BY_SESSION[session_id] = max(
                    int(_PENDING_PREFILL_WINDOW_BY_SESSION.get(session_id, 0) or 0),
                    int(seq.num_token_ids),
                )
                seq._sdar_gap_force_prefill = False
            _FORCE_FULL_WINDOW_TOKENS = max(
                int(_PENDING_PREFILL_WINDOW_BY_SESSION.get(
                    int(getattr(valid_seqs[0], 'session_id', -1)),
                    0,
                ) or 0),
                int(inputs.seq_length[0].item()),
            )

            forward_inputs = dict(
                inputs=inputs,
                delta=delta,
                swap_in_map={},
                swap_out_map={},
                sampling_inputs=sampling_inputs,
                stopping_criteria=stopping_criteria,
                return_logits=return_logits,
                extra_inputs=extra_inputs,
                return_routed_experts=return_routed_experts,
            )
            await self.executor.forward_async(forward_inputs)
            self.forward_inputs = forward_inputs
            return forward_inputs, valid_seqs

        return await original_send_next_inputs_impl(self, prefill, enable_empty)

    InputsMakerAsync._send_next_inputs_impl = _send_next_inputs_impl
    InputsMakerAsync._sdar_gap_remask_patched = True


def apply_gap_remask_patch():
    global _PATCHED
    if _PATCHED:
        return
    _patch_strategy_parser()
    _patch_sdar_model()
    _patch_base_model_agent()
    _patch_dllm_model_agent_strategy()
    _patch_dllm_sequence_strategy()
    _patch_engine_loop()
    _patch_dllm_sequence_runtime()
    _patch_inputs_maker()
    _PATCHED = True
