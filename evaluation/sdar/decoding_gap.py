import json
import math
import os
from pathlib import Path
from typing import List, Optional

import torch
from transformers.cache_utils import DynamicCache

from .decoding_bd3 import (
    BD3withChatTemplate,
    _build_stop_token_sequences,
    _convert_chat_messages,
    _format_with_fast_chat_template,
    _get_stopping_criteria,
    _match_stop_sequences,
    _prepare_block_diffusion_batch,
    block_diffusion_generate,
    get_num_transfer_tokens,
    sample_with_temperature_topk_topp,
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}


def _env_int(name: str, default: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except Exception:
        return default


def _env_float(name: str, default: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except Exception:
        return default


def _normalize_remask_policy(policy: Optional[str]) -> str:
    policy = (policy or 'gap_head').strip().lower().replace('-', '_')
    aliases = {
        'sdar': 'none',
        'no_remask': 'none',
        'disabled': 'none',
        'head': 'gap_head',
        'trained': 'gap_head',
        'trained_head': 'gap_head',
        'random': 'uniform',
        'conf': 'low_confidence',
        'confidence': 'low_confidence',
        'low_conf': 'low_confidence',
        'budget_conf': 'budget_confidence',
        'budget_confidence': 'budget_confidence',
        'budget_low_confidence': 'budget_confidence',
    }
    return aliases.get(policy, policy)


def _remask_budget_limit(
    candidate_count: int,
    max_remask_candidates: int,
    remask_budget_ratio: float,
) -> int:
    candidate_count = max(0, int(candidate_count))
    if candidate_count <= 0:
        return 0
    max_remask_candidates = max(1, int(max_remask_candidates))
    remask_budget_ratio = max(0.0, float(remask_budget_ratio))
    if remask_budget_ratio > 0.0:
        ratio_limit = int(math.ceil(candidate_count * min(remask_budget_ratio, 1.0)))
        return min(candidate_count, max(1, ratio_limit), max_remask_candidates)
    return min(candidate_count, max_remask_candidates)


def _resolve_remask_score_backend(model) -> str:
    backend = os.getenv('SDAR_REMASK_SCORE_BACKEND', 'auto').strip().lower() or 'auto'
    has_remask_head = hasattr(model, 'gap_remask_head') and _checkpoint_has_gap_remask_head(model)
    if backend == 'disabled':
        return 'disabled'
    if backend == 'head':
        return 'head' if has_remask_head else 'disabled'
    if backend == 'confidence':
        return 'confidence'
    if backend == 'auto':
        return 'head' if has_remask_head else 'confidence'
    return 'head' if has_remask_head else 'confidence'


def _gap_head_logits(model, hidden_states, lm_logits):
    """Run the current head or the exact FP32 path used for the 64.4% run."""
    head = model.gap_remask_head
    mode = os.getenv('SDAR_REMASK_HEAD_MODE', 'current').strip().lower()
    if mode != 'legacy_64p4':
        return head(hidden_states, lm_logits)

    # This is the pre-VGR GapRemaskHead.forward implementation.  Keeping
    # low_confidence in float32 matters for decisions near threshold 0.5.
    residual_hidden = head.up_proj(hidden_states)
    confidence_features, low_confidence = head.build_confidence_features(lm_logits.float())
    residual_hidden = residual_hidden + head.conf_proj(
        confidence_features.to(hidden_states.dtype)
    )
    base_logit = head._score_to_logit(low_confidence)
    residual_logit = head.down_proj(torch.nn.functional.gelu(residual_hidden)).squeeze(-1)
    return head.base_scale * base_logit + head.residual_scale * residual_logit


def _checkpoint_has_gap_remask_head(model) -> bool:
    cached = getattr(model, '_gap_remask_head_checkpoint_present', None)
    if cached is not None:
        return bool(cached)

    model_path = Path(
        str(
            getattr(model, '_sdar_weights_path', '')
            or getattr(model.config, '_name_or_path', '')
            or ''
        )
    ).expanduser()
    present = False
    try:
        index_path = model_path / 'model.safetensors.index.json'
        if index_path.is_file():
            with open(index_path, 'r', encoding='utf-8') as f:
                weight_map = json.load(f).get('weight_map', {})
            present = any(key.startswith('gap_remask_head.') for key in weight_map)
        else:
            single_path = model_path / 'model.safetensors'
            if single_path.is_file():
                try:
                    from safetensors import safe_open

                    with safe_open(str(single_path), framework='pt') as f:
                        present = any(key.startswith('gap_remask_head.') for key in f.keys())
                except Exception:
                    present = False
    except Exception:
        present = False

    setattr(model, '_gap_remask_head_checkpoint_present', present)
    return present


def _collect_trace_token_snapshots(
    x: torch.LongTensor,
    window_inputs: torch.LongTensor,
    prompt_length: int,
    window_token_start: int,
):
    generated_window_start = max(prompt_length - window_token_start, 0)
    generated_window = window_inputs[:, generated_window_start:]
    prefix = x[:, prompt_length:window_token_start]
    if prefix.shape[1] > 0:
        generated_prefix = torch.cat((prefix, generated_window), dim=1)
    else:
        generated_prefix = generated_window
    return generated_prefix.detach().cpu().tolist(), generated_window.detach().cpu().tolist()


def _map_gap_strategy_to_bd3(strategy: str) -> str:
    if strategy == 'random':
        return 'random'
    return 'low_confidence'


def _select_block_positions(
    block_scores: torch.FloatTensor,
    masked_local_indices: torch.LongTensor,
    num_transfer_tokens: int,
    strategy: str,
    confidence_threshold: float,
) -> torch.LongTensor:
    k = min(num_transfer_tokens, int(masked_local_indices.numel()))
    if k <= 0:
        return masked_local_indices[:0]

    if strategy == 'low_confidence_dynamic':
        high_conf_mask = block_scores > confidence_threshold
        if int(high_conf_mask.sum().item()) >= num_transfer_tokens:
            return masked_local_indices[high_conf_mask]

        topk = torch.topk(block_scores, k=k, sorted=False).indices
        return masked_local_indices[topk]
    if strategy == 'low_confidence_static':
        topk = torch.topk(block_scores, k=k, sorted=False).indices
        return masked_local_indices[topk]
    if strategy == 'sequential':
        return masked_local_indices[:k]

    raise ValueError(f'Unsupported rollout strategy: {strategy}')


def _select_window_transfer_tokens(
    masked_indices: torch.BoolTensor,
    proposal_scores_full: torch.FloatTensor,
    block_size: int,
    num_transfer_tokens: int,
    strategy: str,
    confidence_threshold: float,
) -> torch.BoolTensor:
    reveal_mask = torch.zeros_like(masked_indices)
    if num_transfer_tokens <= 0:
        return reveal_mask

    batch_size, seq_len = masked_indices.shape
    for batch_idx in range(batch_size):
        for block_start in range(0, seq_len, block_size):
            block_end = min(block_start + block_size, seq_len)
            block_mask = masked_indices[batch_idx, block_start:block_end]
            if not block_mask.any():
                continue

            masked_local_indices = torch.nonzero(block_mask, as_tuple=False).flatten()
            block_scores = proposal_scores_full[batch_idx, block_start:block_end][masked_local_indices]
            chosen = _select_block_positions(
                block_scores=block_scores,
                masked_local_indices=masked_local_indices,
                num_transfer_tokens=num_transfer_tokens,
                strategy=strategy,
                confidence_threshold=confidence_threshold,
            )
            reveal_mask[batch_idx, block_start:block_end][chosen] = True

    return reveal_mask


def _augment_window_attention_mask_with_latest_blocks(
    window_attention_mask: torch.Tensor,
    block_length: int,
    peek_latest_blocks: int,
) -> torch.Tensor:
    peek_latest_blocks = max(0, int(peek_latest_blocks))
    if peek_latest_blocks <= 0:
        return window_attention_mask

    seq_len = int(window_attention_mask.shape[-2])
    total_blocks = int(math.ceil(seq_len / max(1, block_length)))
    if total_blocks <= 1:
        return window_attention_mask

    peek_latest_blocks = min(peek_latest_blocks, total_blocks - 1)
    latest_block_start = max(0, seq_len - peek_latest_blocks * block_length)
    if latest_block_start <= 0:
        return window_attention_mask

    augmented_mask = window_attention_mask.clone()
    augmented_mask[:, :, :latest_block_start, latest_block_start:seq_len] = 1
    return augmented_mask


def _augment_window_attention_mask_with_visible_tokens(
    window_attention_mask: torch.Tensor,
    window_inputs: torch.LongTensor,
    mask_id: int,
) -> torch.Tensor:
    visible_mask = window_inputs.ne(mask_id)
    if not visible_mask.any():
        return window_attention_mask

    augmented_mask = window_attention_mask.clone()
    q_len = int(window_inputs.shape[1])
    kv_len = int(augmented_mask.shape[-1])
    if kv_len < q_len:
        return augmented_mask

    visible_columns = torch.zeros_like(augmented_mask)
    visible_columns[:, :, :, kv_len - q_len:kv_len] = visible_mask[:, None, None, :].to(
        dtype=augmented_mask.dtype
    )
    augmented_mask = torch.maximum(augmented_mask, visible_columns)
    return augmented_mask


@torch.no_grad()
def _decode_masked_window(
    model,
    window_inputs,
    window_attention_mask,
    window_position_ids,
    prefix_cache,
    mask_id,
    block_length,
    denoising_steps,
    temperature,
    top_k,
    top_p,
    rollout_strategy,
    confidence_threshold,
    denoise_peek_latest_blocks=0,
    denoise_full_visible_context=False,
):
    rollout_steps = max(1, int(denoising_steps))
    transfer_schedule = get_num_transfer_tokens(block_length, rollout_steps).to(window_inputs.device)
    current_inputs = window_inputs.clone()
    current_stage = 0

    while True:
        masked_indices = current_inputs.eq(mask_id)
        if not masked_indices.any():
            break

        current_attention_mask = window_attention_mask
        if denoise_full_visible_context:
            current_attention_mask = _augment_window_attention_mask_with_visible_tokens(
                window_attention_mask=current_attention_mask,
                window_inputs=current_inputs,
                mask_id=mask_id,
            )
        elif denoise_peek_latest_blocks > 0:
            current_attention_mask = _augment_window_attention_mask_with_latest_blocks(
                window_attention_mask=current_attention_mask,
                block_length=block_length,
                peek_latest_blocks=denoise_peek_latest_blocks,
            )

        outputs = model(
            current_inputs,
            attention_mask=current_attention_mask,
            position_ids=window_position_ids,
            past_key_values=prefix_cache,
            use_cache=True,
            store_kv=False,
        )
        logits = outputs.logits
        logits[..., mask_id] = float('-inf')

        proposal_ids, proposal_scores = sample_with_temperature_topk_topp(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        proposal_ids = torch.where(masked_indices, proposal_ids, current_inputs)
        proposal_scores_full = torch.where(
            masked_indices,
            proposal_scores,
            torch.full_like(proposal_scores, float('-inf')),
        )

        if current_stage >= rollout_steps:
            current_inputs[masked_indices] = proposal_ids[masked_indices]
            break

        reveal_mask = _select_window_transfer_tokens(
            masked_indices=masked_indices,
            proposal_scores_full=proposal_scores_full,
            block_size=block_length,
            num_transfer_tokens=int(transfer_schedule[current_stage].item()),
            strategy=rollout_strategy,
            confidence_threshold=confidence_threshold,
        )
        fill_mask = reveal_mask if reveal_mask.any() else masked_indices
        current_inputs[fill_mask] = proposal_ids[fill_mask]
        current_stage += 1

    return current_inputs


@torch.no_grad()
def _select_window_remask_tokens(
    model,
    window_inputs,
    window_attention_mask,
    window_position_ids,
    prefix_cache,
    candidate_mask,
    remask_threshold,
    mask_id,
    block_length,
    max_remask_candidates=1,
    remask_policy='gap_head',
    remask_budget_ratio=0.0,
    denoise_peek_latest_blocks=0,
    denoise_full_visible_context=False,
):
    batch_size = window_inputs.shape[0]
    remask_policy = _normalize_remask_policy(remask_policy)
    remask_mask = torch.zeros_like(candidate_mask)
    best_scores = torch.full(
        (batch_size,),
        float('-inf'),
        dtype=torch.float32,
        device=window_inputs.device,
    )
    candidate_counts = candidate_mask.sum(dim=1, dtype=torch.long)
    if not candidate_mask.any():
        return remask_mask, best_scores, candidate_counts

    if remask_policy == 'none':
        return remask_mask, best_scores, candidate_counts
    if remask_policy == 'uniform':
        random_scores = torch.rand(candidate_mask.shape, device=window_inputs.device)
        random_scores = random_scores.masked_fill(~candidate_mask, float('-inf'))
        best_scores = random_scores.max(dim=1).values
        for row_idx in range(batch_size):
            row_candidates = candidate_mask[row_idx].nonzero(as_tuple=False).squeeze(-1)
            limit = _remask_budget_limit(
                candidate_count=int(row_candidates.numel()),
                max_remask_candidates=max_remask_candidates,
                remask_budget_ratio=remask_budget_ratio,
            )
            if limit <= 0:
                continue
            order = torch.randperm(row_candidates.numel(), device=window_inputs.device)[:limit]
            remask_mask[row_idx, row_candidates[order]] = True
        return remask_mask, best_scores, candidate_counts

    current_attention_mask = window_attention_mask
    if denoise_full_visible_context:
        current_attention_mask = _augment_window_attention_mask_with_visible_tokens(
            window_attention_mask=current_attention_mask,
            window_inputs=window_inputs,
            mask_id=mask_id,
        )
    elif denoise_peek_latest_blocks > 0:
        current_attention_mask = _augment_window_attention_mask_with_latest_blocks(
            window_attention_mask=current_attention_mask,
            block_length=block_length,
            peek_latest_blocks=denoise_peek_latest_blocks,
        )

    score_backend = _resolve_remask_score_backend(model)
    outputs = model(
        window_inputs,
        attention_mask=current_attention_mask,
        position_ids=window_position_ids,
        past_key_values=prefix_cache,
        use_cache=True,
        store_kv=False,
        output_hidden_states=True,
    )
    if remask_policy == 'gap_head' and score_backend == 'head':
        hidden_states = outputs.hidden_states[-1]
        remask_scores = torch.sigmoid(_gap_head_logits(model, hidden_states, outputs.logits.float()))
    else:
        logits = outputs.logits.float()
        token_probs = logits.softmax(dim=-1)
        if remask_policy == 'margin':
            top2 = torch.topk(token_probs, k=2, dim=-1).values
            remask_scores = 1.0 - (top2[..., 0] - top2[..., 1])
        else:
            remask_scores = 1.0 - token_probs.max(dim=-1).values

    candidate_scores = remask_scores.masked_fill(~candidate_mask, float('-inf'))
    best_scores = candidate_scores.max(dim=1).values
    remask_mask = torch.zeros_like(candidate_mask)
    if remask_policy == 'budget_confidence':
        for row_idx in range(batch_size):
            row_candidates = candidate_mask[row_idx].nonzero(as_tuple=False).squeeze(-1)
            limit = _remask_budget_limit(
                candidate_count=int(row_candidates.numel()),
                max_remask_candidates=max_remask_candidates,
                remask_budget_ratio=remask_budget_ratio,
            )
            if limit <= 0:
                continue
            row_scores = remask_scores[row_idx, row_candidates]
            topk = torch.topk(row_scores, k=limit, sorted=False).indices
            remask_mask[row_idx, row_candidates[topk]] = True
        return remask_mask, best_scores, candidate_counts

    if remask_policy not in {'gap_head', 'low_confidence', 'margin'}:
        raise ValueError(f'Unsupported remask policy: {remask_policy}')

    eligible_mask = candidate_mask & remask_scores.ge(remask_threshold)
    if eligible_mask.any():
        for row_idx in range(batch_size):
            row_indices = eligible_mask[row_idx].nonzero(as_tuple=False).squeeze(-1)
            if row_indices.numel() <= 0:
                continue
            topk_limit = _remask_budget_limit(
                candidate_count=int(row_indices.numel()),
                max_remask_candidates=max_remask_candidates,
                remask_budget_ratio=remask_budget_ratio,
            )
            if topk_limit <= 0:
                continue
            row_scores = remask_scores[row_idx, row_indices]
            if row_indices.numel() <= topk_limit:
                remask_mask[row_idx, row_indices] = True
                continue
            topk = torch.topk(row_scores, k=topk_limit, sorted=False).indices
            remask_mask[row_idx, row_indices[topk]] = True
    return remask_mask, best_scores, candidate_counts


@torch.no_grad()
def _commit_cached_block(
    model,
    cache,
    x,
    block_diffusion_attention_mask,
    position_ids,
    block_start,
    block_end,
):
    if block_end <= block_start:
        return

    cur_x = x[:, block_start:block_end]
    cur_attn_mask = block_diffusion_attention_mask[:, :, block_start:block_end, :block_end]
    cur_position_ids = position_ids[:, block_start:block_end]
    model(
        cur_x,
        attention_mask=cur_attn_mask,
        position_ids=cur_position_ids,
        past_key_values=cache,
        use_cache=True,
        store_kv=True,
    )


@torch.no_grad()
def _build_prefix_cache(
    model,
    x,
    block_diffusion_attention_mask,
    position_ids,
    prefix_token_end,
):
    cache = DynamicCache()
    if prefix_token_end <= 0:
        return cache

    cur_x = x[:, :prefix_token_end]
    cur_attn_mask = block_diffusion_attention_mask[:, :, :prefix_token_end, :prefix_token_end]
    cur_position_ids = position_ids[:, :prefix_token_end]
    model(
        cur_x,
        attention_mask=cur_attn_mask,
        position_ids=cur_position_ids,
        past_key_values=cache,
        use_cache=True,
        store_kv=True,
    )
    return cache


@torch.no_grad()
def block_diffusion_gap_generate(
    model,
    tokenizer,
    prompt,
    mask_id,
    gen_length=128,
    block_length=8,
    denoising_steps=8,
    temperature=0.0,
    top_k=0,
    top_p=1.0,
    remasking_strategy='low_confidence_dynamic',
    confidence_threshold=1.0,
    remask_threshold=0.15,
    remask_start_ratio=0.0,
    remask_interval_blocks=1,
    remask_window_blocks=3,
    max_remask_candidates=1,
    remask_policy=None,
    remask_budget_ratio=0.0,
    max_remask_steps_per_example=0,
    remask_start_tokens=None,
    remask_prefix_guard_tokens=None,
    remask_tail_guard_blocks=0,
    strict_prefix_identical=False,
    denoise_peek_latest_blocks=0,
    denoise_full_visible_context=False,
    stopping_criteria_sequences=None,
    trace_inputs=None,
):
    input_ids, prompt_length, total_length, block_diffusion_attention_mask, position_ids, x = (
        _prepare_block_diffusion_batch(prompt, mask_id, gen_length, block_length, model.device)
    )
    batch_size = input_ids.shape[0]

    num_blocks = total_length // block_length
    prefill_blocks = prompt_length // block_length
    prefill_length = prefill_blocks * block_length
    prefix_cache = DynamicCache()
    remask_window_blocks = max(1, int(remask_window_blocks))
    remask_interval_blocks = max(1, int(remask_interval_blocks))
    max_remask_candidates = max(1, int(max_remask_candidates))
    remask_policy = _normalize_remask_policy(
        os.getenv('SDAR_REMASK_POLICY', remask_policy or 'gap_head')
    )
    remask_budget_ratio = max(
        0.0,
        float(os.getenv('SDAR_REMASK_BUDGET_RATIO', str(remask_budget_ratio))),
    )
    max_remask_steps_per_example = max(
        0,
        int(
            os.getenv(
                'SDAR_MAX_REMASK_STEPS_PER_EXAMPLE',
                str(max_remask_steps_per_example),
            )
        ),
    )
    remask_score_backend = _resolve_remask_score_backend(model)
    if remask_policy == 'gap_head':
        gap_enabled = (
            bool(getattr(model.config, 'gap_enable', False))
            and remask_score_backend != 'disabled'
        )
    else:
        gap_enabled = remask_policy != 'none'
    remask_start_tokens = (
        None if remask_start_tokens is None else max(0, int(remask_start_tokens))
    )
    if remask_prefix_guard_tokens is None:
        remask_prefix_guard_tokens = remask_start_tokens or 0
    else:
        remask_prefix_guard_tokens = max(0, int(remask_prefix_guard_tokens))
    remask_tail_guard_blocks = max(0, int(remask_tail_guard_blocks))
    strict_prefix_identical = bool(strict_prefix_identical)
    denoise_peek_latest_blocks = max(0, int(denoise_peek_latest_blocks))
    denoise_full_visible_context = bool(denoise_full_visible_context)
    remask_disabled = remask_policy == 'none' or (not gap_enabled) or remask_threshold >= 1.0
    if remask_disabled:
        gap_enabled = False
        # No remask means no future rollback, so we can commit every finished block immediately.
        remask_window_blocks = 1
    total_generation_blocks = max(num_blocks - prefill_blocks, 1)
    if remask_start_tokens is None:
        first_remask_block = max(
            remask_window_blocks,
            int(math.ceil(total_generation_blocks * remask_start_ratio)),
        )
    else:
        first_remask_block = max(
            remask_window_blocks,
            int(math.ceil(remask_start_tokens / block_length)),
        )
    window_start_block = prefill_blocks
    steps_with_remask = torch.zeros(batch_size, dtype=torch.long, device=x.device)
    total_remasked_tokens = torch.zeros(batch_size, dtype=torch.long, device=x.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=x.device)
    has_triggered_remask = False
    event_trace_path = os.getenv('SDAR_REMASK_EVENT_TRACE_PATH')
    event_trace_records = [] if event_trace_path else None
    if trace_inputs is None:
        trace_inputs = [None] * batch_size

    if prefill_length > 0:
        prefix_cache = _build_prefix_cache(
            model=model,
            x=x,
            block_diffusion_attention_mask=block_diffusion_attention_mask,
            position_ids=position_ids,
            prefix_token_end=prefill_length,
        )

    for block_idx in range(prefill_blocks, num_blocks):
        if bool(finished.all().item()):
            break

        generated_blocks = (block_idx - prefill_blocks) + 1
        remask_progress = generated_blocks / total_generation_blocks
        remask_active = gap_enabled and generated_blocks >= first_remask_block
        if remask_start_tokens is None:
            remask_active = remask_active and remask_progress >= remask_start_ratio
        remask_active = remask_active and (generated_blocks - first_remask_block) % remask_interval_blocks == 0

        effective_window_blocks = remask_window_blocks
        if strict_prefix_identical and not remask_active and not has_triggered_remask:
            effective_window_blocks = 1

        target_window_start_block = max(prefill_blocks, block_idx + 1 - effective_window_blocks)
        cache_rebuilt = False
        if target_window_start_block < window_start_block:
            window_start_block = target_window_start_block
            prefix_cache = _build_prefix_cache(
                model=model,
                x=x,
                block_diffusion_attention_mask=block_diffusion_attention_mask,
                position_ids=position_ids,
                prefix_token_end=window_start_block * block_length,
            )
            cache_rebuilt = True

        while block_idx - window_start_block >= effective_window_blocks:
            commit_start = window_start_block * block_length
            commit_end = commit_start + block_length
            _commit_cached_block(
                model=model,
                cache=prefix_cache,
                x=x,
                block_diffusion_attention_mask=block_diffusion_attention_mask,
                position_ids=position_ids,
                block_start=commit_start,
                block_end=commit_end,
            )
            window_start_block += 1

        window_token_start = window_start_block * block_length
        window_token_end = (block_idx + 1) * block_length
        window_slice = slice(window_token_start, window_token_end)
        frozen_window_inputs = x[:, window_slice].clone()
        window_inputs = x[:, window_slice].clone()
        window_attention_mask = block_diffusion_attention_mask[:, :, window_token_start:window_token_end, :window_token_end]
        window_position_ids = position_ids[:, window_slice]

        window_inputs = _decode_masked_window(
            model=model,
            window_inputs=window_inputs,
            window_attention_mask=window_attention_mask,
            window_position_ids=window_position_ids,
            prefix_cache=prefix_cache,
            mask_id=mask_id,
            block_length=block_length,
            denoising_steps=denoising_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rollout_strategy=remasking_strategy,
            confidence_threshold=confidence_threshold,
            denoise_peek_latest_blocks=denoise_peek_latest_blocks,
            denoise_full_visible_context=denoise_full_visible_context,
        )
        trace_records_by_row = None
        if event_trace_records is not None:
            full_before_token_ids, window_before_token_ids = _collect_trace_token_snapshots(
                x=x,
                window_inputs=window_inputs,
                prompt_length=prompt_length,
                window_token_start=window_token_start,
            )
            trace_records_by_row = {}
            for row_idx in range(batch_size):
                if bool(finished[row_idx].item()):
                    continue
                trace_records_by_row[row_idx] = {
                    'input': trace_inputs[row_idx],
                    'block_idx': int(block_idx),
                    'window_start_block': int(window_start_block),
                    'window_token_start': int(window_token_start),
                    'window_token_end': int(window_token_end),
                    'generated_blocks': None,
                    'total_generation_blocks': int(total_generation_blocks),
                    'first_remask_block': int(first_remask_block),
                    'strict_prefix_identical': bool(strict_prefix_identical),
                    'denoise_peek_latest_blocks': int(denoise_peek_latest_blocks),
                    'denoise_full_visible_context': bool(denoise_full_visible_context),
                    'remask_score_backend': remask_score_backend,
                    'remask_policy': remask_policy,
                    'remask_budget_ratio': float(remask_budget_ratio),
                    'max_remask_steps_per_example': int(max_remask_steps_per_example),
                    'remask_steps_used': int(steps_with_remask[row_idx].item()),
                    'remask_budget_exhausted': False,
                    'effective_window_blocks': int(effective_window_blocks),
                    'cache_rebuilt': bool(cache_rebuilt),
                    'remask_progress': None,
                    'prompt_length': int(prompt_length),
                    'remask_active': False,
                    'candidate_count': 0,
                    'best_score': None,
                    'score_margin': None,
                    'remask_threshold': float(remask_threshold),
                    'max_remask_candidates': int(max_remask_candidates),
                    'remask_policy': remask_policy,
                    'remask_budget_ratio': float(remask_budget_ratio),
                    'candidate_positions': [],
                    'remasked_positions': [],
                    'triggered': False,
                    'remasked_tokens': 0,
                    'generated_before_token_ids': full_before_token_ids[row_idx],
                    'window_before_token_ids': window_before_token_ids[row_idx],
                    'generated_with_masks_token_ids': None,
                    'window_with_masks_token_ids': None,
                    'generated_after_token_ids': full_before_token_ids[row_idx],
                    'window_after_token_ids': window_before_token_ids[row_idx],
                }

        if trace_records_by_row is not None:
            for row_idx, record in trace_records_by_row.items():
                record['generated_blocks'] = int(generated_blocks)
                record['remask_progress'] = float(remask_progress)
                record['remask_active'] = bool(remask_active)
                record['denoise_peek_latest_blocks'] = int(denoise_peek_latest_blocks)
                record['denoise_full_visible_context'] = bool(denoise_full_visible_context)
                record['effective_window_blocks'] = int(effective_window_blocks)
                record['cache_rebuilt'] = bool(cache_rebuilt)

        if remask_active:
            stop_finished = torch.zeros_like(finished)
            if stopping_criteria_sequences:
                generated_prefix = torch.cat(
                    (
                        x[:, prompt_length:window_token_start],
                        window_inputs[:, max(prompt_length - window_token_start, 0):],
                    ),
                    dim=1,
                )
                stop_finished = _match_stop_sequences(generated_prefix, stopping_criteria_sequences)
            global_positions = torch.arange(window_token_start, window_token_end, device=x.device).unsqueeze(0)
            if max_remask_steps_per_example > 0:
                budget_exhausted = steps_with_remask.ge(max_remask_steps_per_example)
            else:
                budget_exhausted = torch.zeros_like(finished)
            active_rows = ~(finished | stop_finished | budget_exhausted)
            candidate_mask = (
                global_positions.ge(prompt_length + remask_prefix_guard_tokens)
                & window_inputs.ne(mask_id)
                & active_rows.unsqueeze(1)
            )
            if remask_tail_guard_blocks > 0:
                tail_guard_start = window_token_end - remask_tail_guard_blocks * block_length
                candidate_mask &= global_positions.lt(tail_guard_start)
            remask_mask, best_scores, candidate_counts = _select_window_remask_tokens(
                model=model,
                window_inputs=window_inputs,
                window_attention_mask=window_attention_mask,
                window_position_ids=window_position_ids,
                prefix_cache=prefix_cache,
                candidate_mask=candidate_mask,
                remask_threshold=remask_threshold,
                mask_id=mask_id,
                block_length=block_length,
                max_remask_candidates=max_remask_candidates,
                remask_policy=remask_policy,
                remask_budget_ratio=remask_budget_ratio,
                denoise_peek_latest_blocks=denoise_peek_latest_blocks,
                denoise_full_visible_context=denoise_full_visible_context,
            )
            remask_counts = remask_mask.sum(dim=1)
            if trace_records_by_row is not None:
                for row_idx in range(batch_size):
                    record = trace_records_by_row.get(row_idx)
                    if record is None:
                        continue
                    record['remask_steps_used'] = int(steps_with_remask[row_idx].item())
                    record['remask_budget_exhausted'] = bool(budget_exhausted[row_idx].item())
                    if not bool(active_rows[row_idx].item()):
                        continue
                    best_score_value = None
                    score_margin = None
                    if torch.isfinite(best_scores[row_idx]):
                        best_score_value = float(best_scores[row_idx].item())
                        score_margin = best_score_value - float(remask_threshold)
                    record['candidate_count'] = int(candidate_counts[row_idx].item())
                    record['best_score'] = best_score_value
                    record['score_margin'] = score_margin
                    record['triggered'] = bool(remask_counts[row_idx].item() > 0)
                    record['remasked_tokens'] = int(remask_counts[row_idx].item())
                    record['candidate_positions'] = [
                        int(pos)
                        for pos in global_positions[0][candidate_mask[row_idx]].detach().cpu().tolist()
                    ]
                    record['remasked_positions'] = [
                        int(pos)
                        for pos in global_positions[0][remask_mask[row_idx]].detach().cpu().tolist()
                    ]
            if remask_counts.any():
                # In inference we remask only the tokens the head flags inside the latest window.
                window_inputs[remask_mask] = mask_id
                if trace_records_by_row is not None:
                    full_masked_token_ids, window_masked_token_ids = _collect_trace_token_snapshots(
                        x=x,
                        window_inputs=window_inputs,
                        prompt_length=prompt_length,
                        window_token_start=window_token_start,
                    )
                    for row_idx, record in trace_records_by_row.items():
                        if not record['triggered']:
                            continue
                        record['generated_with_masks_token_ids'] = full_masked_token_ids[row_idx]
                        record['window_with_masks_token_ids'] = window_masked_token_ids[row_idx]
                steps_with_remask += remask_counts.gt(0).to(dtype=torch.long)
                total_remasked_tokens += remask_counts.to(dtype=torch.long)
                window_inputs = _decode_masked_window(
                    model=model,
                    window_inputs=window_inputs,
                    window_attention_mask=window_attention_mask,
                    window_position_ids=window_position_ids,
                    prefix_cache=prefix_cache,
                    mask_id=mask_id,
                    block_length=block_length,
                    denoising_steps=denoising_steps,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    rollout_strategy=remasking_strategy,
                    confidence_threshold=confidence_threshold,
                    denoise_peek_latest_blocks=denoise_peek_latest_blocks,
                    denoise_full_visible_context=denoise_full_visible_context,
                )
                if trace_records_by_row is not None:
                    full_after_token_ids, window_after_token_ids = _collect_trace_token_snapshots(
                        x=x,
                        window_inputs=window_inputs,
                        prompt_length=prompt_length,
                        window_token_start=window_token_start,
                    )
                    for row_idx, record in trace_records_by_row.items():
                        if not record['triggered']:
                            continue
                        record['generated_after_token_ids'] = full_after_token_ids[row_idx]
                        record['window_after_token_ids'] = window_after_token_ids[row_idx]
                has_triggered_remask = True

        if finished.any():
            window_inputs[finished] = frozen_window_inputs[finished]
        x[:, window_slice] = window_inputs
        if trace_records_by_row is not None:
            for row_idx in sorted(trace_records_by_row):
                event_trace_records.append(trace_records_by_row[row_idx])

        if stopping_criteria_sequences:
            generated_prefix = x[:, prompt_length:window_token_end]
            finished |= _match_stop_sequences(generated_prefix, stopping_criteria_sequences)
        if bool(finished.all().item()):
            break

    trace_path = os.getenv('SDAR_REMASK_TRACE_PATH')
    if trace_path:
        with open(trace_path, 'a', encoding='utf-8') as f:
            for row_idx in range(batch_size):
                record = {
                    'input': trace_inputs[row_idx],
                    'steps_with_remask': int(steps_with_remask[row_idx].item()),
                    'total_remasked_tokens': int(total_remasked_tokens[row_idx].item()),
                    'gap_enabled': gap_enabled,
                    'remask_start_ratio': remask_start_ratio,
                    'remask_start_tokens': remask_start_tokens,
                    'remask_prefix_guard_tokens': remask_prefix_guard_tokens,
                    'remask_interval_blocks': remask_interval_blocks,
                    'remask_window_blocks': remask_window_blocks,
                    'remask_tail_guard_blocks': remask_tail_guard_blocks,
                    'strict_prefix_identical': strict_prefix_identical,
                    'denoise_peek_latest_blocks': denoise_peek_latest_blocks,
                    'denoise_full_visible_context': denoise_full_visible_context,
                    'remask_score_backend': remask_score_backend,
                    'remask_policy': remask_policy,
                    'remask_budget_ratio': remask_budget_ratio,
                    'max_remask_steps_per_example': max_remask_steps_per_example,
                    'remask_budget_exhausted': (
                        bool(steps_with_remask[row_idx].item() >= max_remask_steps_per_example)
                        if max_remask_steps_per_example > 0
                        else False
                    ),
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
    if event_trace_path and event_trace_records:
        with open(event_trace_path, 'a', encoding='utf-8') as f:
            for record in event_trace_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')

    return x


class SDARGapwithChatTemplate(BD3withChatTemplate):
    def _generate_ar_baseline(
        self,
        tokens,
        batch_size: int,
        max_out_len: int,
        min_out_len: Optional[int],
        stopping_criteria: List[str],
        generation_kwargs,
    ) -> List[str]:
        hf_generation_kwargs = {}
        if stopping_criteria:
            hf_generation_kwargs['stopping_criteria'] = _get_stopping_criteria(
                stopping_criteria,
                self.tokenizer,
                batch_size,
            )
        if max_out_len is not None:
            hf_generation_kwargs['max_new_tokens'] = max_out_len
        if min_out_len is not None:
            hf_generation_kwargs['min_new_tokens'] = min_out_len
        hf_generation_kwargs['pad_token_id'] = self.tokenizer.pad_token_id
        hf_generation_kwargs['use_cache'] = True

        temperature = float(generation_kwargs.get('temperature', 0.0))
        top_k = int(generation_kwargs.get('top_k', 0))
        top_p = float(generation_kwargs.get('top_p', 1.0))
        do_sample = temperature > 0.0 or top_k > 1 or top_p < 1.0
        hf_generation_kwargs['do_sample'] = do_sample
        if do_sample:
            hf_generation_kwargs['temperature'] = max(temperature, 1e-5)
            if top_k > 0:
                hf_generation_kwargs['top_k'] = top_k
            if top_p < 1.0:
                hf_generation_kwargs['top_p'] = top_p

        outputs = self.model.generate(**tokens, **hf_generation_kwargs)
        outputs = outputs[:, tokens['input_ids'].shape[1]:]

        decodeds = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        decodeds = [t.replace('<|MASK|>', '') for t in decodeds]
        for stop in stopping_criteria:
            decodeds = [t.split(stop)[0] for t in decodeds]
        return decodeds

    def generate(
        self,
        inputs: List[str],
        max_out_len: int,
        min_out_len: Optional[int] = None,
        stopping_criteria: List[str] = [],
        **kwargs,
    ) -> List[str]:
        messages = _convert_chat_messages(inputs)
        batch_size = len(messages)

        tokenize_kwargs = dict(
            return_tensors='pt',
            padding=True,
            truncation=True,
            add_special_tokens=True,
            max_length=self.max_seq_len,
        )

        if self.fastchat_template:
            messages = _format_with_fast_chat_template(messages, self.fastchat_template)
            tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)
        else:
            messages = [
                self.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                for m in messages
            ]
            tokenize_kwargs['add_special_tokens'] = False
            tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)

        tokens = {k: v.to(self.model.device) for k, v in tokens.items()}

        if self.mode == 'mid':
            max_prompt_len = self.max_seq_len - max_out_len
            half_max_prompt_len = max_prompt_len // 2
            if half_max_prompt_len > 0 and tokens['input_ids'].shape[1] > max_prompt_len:
                for key in tokens.keys():
                    if tokens[key].shape[1] > max_prompt_len:
                        field_values = tokens[key]
                        tokens[key] = torch.cat(
                            (field_values[:, :half_max_prompt_len], field_values[:, -half_max_prompt_len:]),
                            dim=1,
                        )

        generation_kwargs = self.generation_kwargs.copy()
        generation_kwargs.update(kwargs)
        decode_backend = os.getenv(
            'SDAR_DECODE_BACKEND',
            generation_kwargs.get('decode_backend', 'gap'),
        ).lower()

        stopping_criteria = list(set(stopping_criteria + self.stop_words))

        if decode_backend == 'ar':
            return self._generate_ar_baseline(
                tokens=tokens,
                batch_size=batch_size,
                max_out_len=max_out_len,
                min_out_len=min_out_len,
                stopping_criteria=stopping_criteria,
                generation_kwargs=generation_kwargs,
            )
        if decode_backend not in {'gap', 'bd3'}:
            raise ValueError(f'Unsupported decode backend: {decode_backend}')

        if stopping_criteria:
            generation_kwargs['stopping_criteria'] = _get_stopping_criteria(
                stopping_criteria, self.tokenizer, batch_size
            )
        if max_out_len is not None:
            generation_kwargs['max_new_tokens'] = max_out_len
        if min_out_len is not None:
            generation_kwargs['min_new_tokens'] = min_out_len
        generation_kwargs['pad_token_id'] = self.tokenizer.pad_token_id

        stopping_criteria_sequences = _build_stop_token_sequences(
            stopping_criteria, self.tokenizer
        )

        seq_len = tokens['input_ids'].shape[1]
        prompt_bucket_size = max(
            1,
            int(os.getenv('SDAR_PROMPT_BUCKET_SIZE', generation_kwargs.get('prompt_bucket_size', 32))),
        )
        if 'attention_mask' in tokens:
            prompt_lengths = tokens['attention_mask'].sum(dim=1, dtype=torch.long).tolist()
        else:
            prompt_lengths = [seq_len] * batch_size

        grouped_indices = {}
        for row_idx, prompt_len in enumerate(prompt_lengths):
            bucket_key = ((int(prompt_len) + prompt_bucket_size - 1) // prompt_bucket_size) * prompt_bucket_size
            grouped_indices.setdefault(bucket_key, []).append(row_idx)

        decodeds = [''] * batch_size
        for _, row_indices in sorted(grouped_indices.items()):
            row_index_tensor = torch.tensor(row_indices, dtype=torch.long, device=self.model.device)
            group_tokens = {}
            group_prompt_len = max(prompt_lengths[row_idx] for row_idx in row_indices)
            for key, value in tokens.items():
                group_value = value.index_select(0, row_index_tensor)
                if group_value.dim() >= 2 and group_value.shape[1] == seq_len:
                    # Tokenizer uses left padding, so keep the right-aligned prompt suffix.
                    group_value = group_value[:, -group_prompt_len:]
                group_tokens[key] = group_value

            if decode_backend == 'bd3':
                outputs = block_diffusion_generate(
                    self.model,
                    self.tokenizer,
                    group_tokens,
                    mask_id=generation_kwargs.get('mask_id', self.model.config.mask_token_id),
                    gen_length=generation_kwargs.get('gen_length', max_out_len),
                    block_length=generation_kwargs.get(
                        'block_length', getattr(self.model.config, 'block_size', 4)
                    ),
                    denoising_steps=generation_kwargs.get(
                        'denoising_steps',
                        generation_kwargs.get('block_length', getattr(self.model.config, 'block_size', 4)),
                    ),
                    temperature=generation_kwargs.get('temperature', 0.0),
                    top_k=generation_kwargs.get('top_k', 0),
                    top_p=generation_kwargs.get('top_p', 1.0),
                    remasking=_map_gap_strategy_to_bd3(
                        generation_kwargs.get(
                            'remasking_strategy',
                            getattr(self.model.config, 'gap_rollout_strategy', 'low_confidence_dynamic'),
                        )
                    ),
                    threshold=generation_kwargs.get(
                        'confidence_threshold',
                        getattr(self.model.config, 'gap_rollout_confidence_threshold', 0.95),
                    ),
                    stopping_criteria_sequences=stopping_criteria_sequences,
                )[:, group_tokens['input_ids'].shape[1] :]
            else:
                outputs = block_diffusion_gap_generate(
                    self.model,
                    self.tokenizer,
                    group_tokens,
                    mask_id=generation_kwargs.get('mask_id', self.model.config.mask_token_id),
                    gen_length=generation_kwargs.get('gen_length', max_out_len),
                    block_length=generation_kwargs.get(
                        'block_length', getattr(self.model.config, 'block_size', 4)
                    ),
                    denoising_steps=generation_kwargs.get(
                        'denoising_steps',
                        generation_kwargs.get('block_length', getattr(self.model.config, 'block_size', 4)),
                    ),
                    temperature=generation_kwargs.get('temperature', 0.0),
                    top_k=generation_kwargs.get('top_k', 0),
                    top_p=generation_kwargs.get('top_p', 1.0),
                    remasking_strategy=generation_kwargs.get(
                        'remasking_strategy',
                        getattr(self.model.config, 'gap_rollout_strategy', 'low_confidence_dynamic'),
                    ),
                    confidence_threshold=generation_kwargs.get(
                        'confidence_threshold',
                        getattr(self.model.config, 'gap_rollout_confidence_threshold', 0.95),
                    ),
                    remask_threshold=generation_kwargs.get(
                        'remask_threshold', getattr(self.model.config, 'gap_remask_threshold', 0.5)
                    ),
                    remask_start_ratio=generation_kwargs.get('remask_start_ratio', 0.0),
                    remask_interval_blocks=generation_kwargs.get('remask_interval_blocks', 1),
                    remask_window_blocks=generation_kwargs.get(
                        'remask_window_blocks',
                        getattr(self.model.config, 'gap_remask_window_blocks', 5),
                    ),
                    max_remask_candidates=generation_kwargs.get(
                        'max_remask_candidates',
                        getattr(self.model.config, 'gap_remask_adv_max_candidates', 1),
                    ),
                    remask_policy=generation_kwargs.get(
                        'remask_policy',
                        os.getenv('SDAR_REMASK_POLICY', 'gap_head'),
                    ),
                    remask_budget_ratio=generation_kwargs.get(
                        'remask_budget_ratio',
                        _env_float('SDAR_REMASK_BUDGET_RATIO', 0.0),
                    ),
                    max_remask_steps_per_example=generation_kwargs.get(
                        'max_remask_steps_per_example',
                        _env_int('SDAR_MAX_REMASK_STEPS_PER_EXAMPLE', 0),
                    ),
                    remask_start_tokens=generation_kwargs.get('remask_start_tokens', 192),
                    remask_prefix_guard_tokens=generation_kwargs.get(
                        'remask_prefix_guard_tokens',
                        generation_kwargs.get('remask_start_tokens', 192),
                    ),
                    remask_tail_guard_blocks=generation_kwargs.get('remask_tail_guard_blocks', 1),
                    strict_prefix_identical=generation_kwargs.get(
                        'strict_prefix_identical',
                        _env_flag('SDAR_STRICT_PREFIX_IDENTICAL', False),
                    ),
                    denoise_peek_latest_blocks=generation_kwargs.get(
                        'denoise_peek_latest_blocks',
                        _env_int('SDAR_DENOISE_PEEK_LATEST_BLOCKS', 0),
                    ),
                    denoise_full_visible_context=generation_kwargs.get(
                        'denoise_full_visible_context',
                        _env_flag('SDAR_DENOISE_FULL_VISIBLE_CONTEXT', False),
                    ),
                    stopping_criteria_sequences=stopping_criteria_sequences,
                    trace_inputs=[inputs[row_idx] for row_idx in row_indices],
                )[:, group_tokens['input_ids'].shape[1] :]

            group_decodeds = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
            group_decodeds = [text.replace('<|MASK|>', '') for text in group_decodeds]
            for stop in stopping_criteria:
                group_decodeds = [text.split(stop)[0] for text in group_decodeds]
            for local_idx, row_idx in enumerate(row_indices):
                decodeds[row_idx] = group_decodeds[local_idx]

        return decodeds
