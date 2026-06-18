import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENCOMPASS_ROOT = REPO_ROOT / 'evaluation' / 'opencompass'
sys.path.insert(0, str(OPENCOMPASS_ROOT))

from opencompass.models.huggingface_bd3 import _prepare_block_diffusion_batch
from opencompass.models.huggingface_sdar_gap import _select_window_remask_tokens


def emit(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=True) + '\n')
    sys.stdout.flush()


def resolve_remask_score_backend(model):
    backend = os.environ.get('SDAR_REMASK_SCORE_BACKEND', 'auto').strip().lower() or 'auto'
    has_remask_head = hasattr(model, 'gap_remask_head') and checkpoint_has_gap_remask_head(model)
    if backend == 'disabled':
        return 'disabled'
    if backend == 'head':
        return 'head' if has_remask_head else 'disabled'
    if backend == 'confidence':
        return 'confidence'
    if backend == 'auto':
        return 'head' if has_remask_head else 'confidence'
    return 'head' if has_remask_head else 'confidence'


def checkpoint_has_gap_remask_head(model):
    cached = getattr(model, '_gap_remask_head_checkpoint_present', None)
    if cached is not None:
        return bool(cached)

    model_path = Path(str(getattr(model.config, '_name_or_path', '') or '')).expanduser()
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
                from safetensors import safe_open

                with safe_open(str(single_path), framework='pt') as f:
                    present = any(key.startswith('gap_remask_head.') for key in f.keys())
    except Exception:
        present = False

    setattr(model, '_gap_remask_head_checkpoint_present', present)
    return present


def load_model():
    model_path = os.environ['SDAR_GAP_SCORE_MODEL_PATH']
    device_name = os.environ.get('SDAR_GAP_SCORE_DEVICE', 'cuda').strip() or 'cuda'
    if device_name.startswith('cuda'):
        if not torch.cuda.is_available():
            device_name = 'cpu'
        else:
            device_count = torch.cuda.device_count()
            if ':' in device_name:
                try:
                    ordinal = int(device_name.split(':', 1)[1])
                except ValueError:
                    ordinal = 0
                if ordinal < 0 or ordinal >= device_count:
                    device_name = 'cuda:0'
            elif device_count <= 0:
                device_name = 'cpu'
    torch_dtype = torch.float16 if device_name.startswith('cuda') else torch.float32
    load_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation='eager',
    )
    if device_name.startswith('cuda'):
        load_kwargs['device_map'] = {'': device_name}
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if not hasattr(config, 'pad_token_id') or config.pad_token_id is None:
        config.pad_token_id = getattr(config, 'eos_token_id', None)
        if config.pad_token_id is None:
            config.pad_token_id = getattr(config, 'bos_token_id', 0)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, config=config, **load_kwargs
    )
    if not device_name.startswith('cuda'):
        model.to(device_name)
    model.eval()
    return model, torch.device(device_name)


@torch.no_grad()
def _score_window_batch_group(model, device, payloads):
    first_payload = payloads[0]
    prompt_lengths = [len(payload['prompt_ids']) for payload in payloads]
    generated_lengths = [len(payload['generated_ids']) for payload in payloads]
    if len(set(generated_lengths)) != 1:
        raise ValueError('A scorer batch group must have one generated length.')

    block_length = int(first_payload['block_length'])
    prompt_remainders = {length % block_length for length in prompt_lengths}
    if len(prompt_remainders) != 1:
        raise ValueError('A scorer batch group must preserve prompt block alignment.')

    batch_size = len(payloads)
    padded_prompt_length = max(prompt_lengths)
    num_generated = generated_lengths[0]
    pad_id = int(getattr(model.config, 'pad_token_id'))
    prompt_ids = torch.full(
        (batch_size, padded_prompt_length),
        pad_id,
        dtype=torch.long,
        device=device,
    )
    prompt_attention_mask = torch.zeros(
        (batch_size, padded_prompt_length),
        dtype=torch.long,
        device=device,
    )
    generated_ids = torch.empty(
        (batch_size, num_generated),
        dtype=torch.long,
        device=device,
    )
    for row_idx, payload in enumerate(payloads):
        row_prompt_ids = torch.tensor(
            payload['prompt_ids'], dtype=torch.long, device=device
        )
        left_padding = padded_prompt_length - int(row_prompt_ids.numel())
        if left_padding % block_length != 0:
            raise ValueError('Prompt padding must contain complete diffusion blocks.')
        prompt_ids[row_idx, left_padding:] = row_prompt_ids
        prompt_attention_mask[row_idx, left_padding:] = 1
        generated_ids[row_idx] = torch.tensor(
            payload['generated_ids'], dtype=torch.long, device=device
        )

    threshold = float(first_payload['threshold'])
    start_block = int(first_payload['start_block'])
    interval_blocks = max(1, int(first_payload['interval_blocks']))
    window_blocks = max(1, int(first_payload.get('window_blocks', 1)))
    max_tokens_per_block = max(
        0, int(first_payload.get('max_tokens_per_block', 0))
    )
    remask_policy = first_payload.get(
        'remask_policy', os.environ.get('SDAR_REMASK_POLICY', 'gap_head')
    )
    remask_budget_ratio = float(
        first_payload.get(
            'remask_budget_ratio',
            os.environ.get('SDAR_REMASK_BUDGET_RATIO', '0.0'),
        )
    )
    tail_guard_blocks = max(
        0,
        int(
            first_payload.get(
                'tail_guard_blocks',
                os.environ.get('SDAR_REMASK_TAIL_GUARD_BLOCKS', '1'),
            )
        ),
    )

    if num_generated < block_length:
        return [None] * batch_size

    gen_length = ((num_generated + block_length - 1) // block_length) * block_length
    prompt = {
        'input_ids': prompt_ids,
        'attention_mask': prompt_attention_mask,
    }
    mask_id = int(getattr(model.config, 'mask_token_id'))
    (
        _,
        prompt_length,
        total_length,
        block_diffusion_attention_mask,
        position_ids,
        x,
    ) = _prepare_block_diffusion_batch(
        prompt,
        mask_id=mask_id,
        gen_length=gen_length,
        block_length=block_length,
        device=device,
    )
    generated_end = min(prompt_length + num_generated, total_length)
    x[:, prompt_length:generated_end] = generated_ids[
        :, : generated_end - prompt_length
    ]

    prefill_blocks = prompt_length // block_length
    block_idx = max(prefill_blocks, (generated_end - 1) // block_length)
    generated_blocks = (block_idx - prefill_blocks) + 1
    if generated_blocks <= 0:
        return [None] * batch_size
    if generated_blocks < start_block:
        return [None] * batch_size
    if (generated_blocks - start_block) % interval_blocks != 0:
        return [None] * batch_size

    window_start_block = max(prefill_blocks, block_idx + 1 - window_blocks)
    window_token_start = window_start_block * block_length
    window_token_end = min((block_idx + 1) * block_length, total_length)
    if window_token_end <= window_token_start:
        return [None] * batch_size
    prefix_cache = DynamicCache()
    if window_token_start > 0:
        model(
            x[:, :window_token_start],
            attention_mask=block_diffusion_attention_mask[:, :, :window_token_start, :window_token_start],
            position_ids=position_ids[:, :window_token_start],
            past_key_values=prefix_cache,
            use_cache=True,
            store_kv=True,
        )

    window_slice = slice(window_token_start, window_token_end)
    window_inputs = x[:, window_slice].clone()
    window_attention_mask = block_diffusion_attention_mask[
        :, :, window_token_start:window_token_end, :window_token_end
    ]
    window_position_ids = position_ids[:, window_slice]

    global_positions = torch.arange(
        window_token_start, window_token_end, device=device
    ).unsqueeze(0).expand(batch_size, -1)
    remask_prefix_guard_tokens = max(
        0,
        int(
            first_payload.get(
                'prefix_guard_tokens', start_block * block_length
            )
        ),
    )
    candidate_mask = (
        global_positions.ge(prompt_length + remask_prefix_guard_tokens)
        & global_positions.lt(generated_end)
        & window_inputs.ne(mask_id)
    )
    if tail_guard_blocks > 0:
        tail_guard_start = window_token_end - tail_guard_blocks * block_length
        candidate_mask &= global_positions.lt(tail_guard_start)

    if not candidate_mask.any():
        return [
            {
                'window_first_block_idx': int(window_start_block - prefill_blocks),
                'window_last_block_idx': int(block_idx - prefill_blocks),
                'triggered_blocks': [],
                'proposed_tokens': 0,
                'best_score': 0.0,
            }
            for _ in payloads
        ]

    max_remask_candidates = max_tokens_per_block if max_tokens_per_block > 0 else 1
    remask_mask, best_scores, candidate_counts = _select_window_remask_tokens(
        model=model,
        window_inputs=window_inputs,
        window_attention_mask=window_attention_mask,
        window_position_ids=window_position_ids,
        prefix_cache=prefix_cache,
        candidate_mask=candidate_mask,
        remask_threshold=threshold,
        mask_id=mask_id,
        block_length=block_length,
        max_remask_candidates=max_remask_candidates,
        remask_policy=remask_policy,
        remask_budget_ratio=remask_budget_ratio,
    )

    proposals = []
    for row_idx in range(batch_size):
        selected_positions = global_positions[row_idx][remask_mask[row_idx]]
        selected_generated_positions = selected_positions - prompt_length
        triggered_blocks_by_idx = {}
        for generated_pos in selected_generated_positions.detach().cpu().tolist():
            generated_pos = int(generated_pos)
            if generated_pos < 0:
                continue
            generated_block_idx = generated_pos // block_length
            triggered_blocks_by_idx[generated_block_idx] = (
                triggered_blocks_by_idx.get(generated_block_idx, 0) + 1
            )

        best_score = (
            float(best_scores[row_idx].item())
            if torch.isfinite(best_scores[row_idx])
            else 0.0
        )
        triggered_blocks = [
            {
                'generated_block_idx': int(triggered_block_idx),
                'proposed_tokens': int(count),
                'best_score': best_score,
            }
            for triggered_block_idx, count in sorted(
                triggered_blocks_by_idx.items()
            )
        ]
        proposals.append(
            {
                'window_first_block_idx': int(
                    window_start_block - prefill_blocks
                ),
                'window_last_block_idx': int(block_idx - prefill_blocks),
                'triggered_blocks': triggered_blocks,
                'proposed_tokens': int(remask_mask[row_idx].sum().item()),
                'best_score': best_score,
                'candidate_count': int(candidate_counts[row_idx].item()),
            }
        )
    return proposals


def _batch_group_key(payload):
    block_length = int(payload['block_length'])
    scoring_options = (
        float(payload['threshold']),
        int(payload['start_block']),
        int(payload['interval_blocks']),
        int(payload.get('window_blocks', 1)),
        int(payload.get('max_tokens_per_block', 0)),
        int(payload.get('prefix_guard_tokens', 0)),
        int(payload.get('tail_guard_blocks', 1)),
        payload.get('remask_policy', 'gap_head'),
        float(payload.get('remask_budget_ratio', 0.0)),
    )
    return (
        block_length,
        len(payload['prompt_ids']) % block_length,
        len(payload['generated_ids']),
        scoring_options,
    )


@torch.no_grad()
def score_windows_with_stats(model, device, payloads):
    if not payloads:
        return [], {
            'num_payloads': 0,
            'num_groups': 0,
            'num_micro_batches': 0,
            'max_micro_batch': 0,
        }
    grouped_indices = defaultdict(list)
    for payload_idx, payload in enumerate(payloads):
        grouped_indices[_batch_group_key(payload)].append(payload_idx)

    max_batch_size = max(
        1, int(os.environ.get('SDAR_GAP_SCORE_BATCH_SIZE', '4'))
    )
    proposals = [None] * len(payloads)
    micro_batch_sizes = []
    for indices in grouped_indices.values():
        for chunk_start in range(0, len(indices), max_batch_size):
            chunk_indices = indices[chunk_start : chunk_start + max_batch_size]
            micro_batch_sizes.append(len(chunk_indices))
            chunk_payloads = [payloads[idx] for idx in chunk_indices]
            chunk_proposals = _score_window_batch_group(
                model, device, chunk_payloads
            )
            for payload_idx, proposal in zip(chunk_indices, chunk_proposals):
                proposals[payload_idx] = proposal
    return proposals, {
        'num_payloads': len(payloads),
        'num_groups': len(grouped_indices),
        'num_micro_batches': len(micro_batch_sizes),
        'max_micro_batch': max(micro_batch_sizes, default=0),
    }


@torch.no_grad()
def score_windows(model, device, payloads):
    proposals, _ = score_windows_with_stats(model, device, payloads)
    return proposals


@torch.no_grad()
def score_window(model, device, payload):
    return score_windows(model, device, [payload])[0]


def main():
    try:
        model, device = load_model()
    except Exception as exc:
        emit({'status': 'error', 'error': str(exc)})
        raise

    emit({'status': 'ready', 'device': str(device), 'remask_score_backend': resolve_remask_score_backend(model)})
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        payload = json.loads(raw_line)
        if payload.get('cmd') == 'shutdown':
            emit({'status': 'ok', 'shutdown': True})
            return
        try:
            if payload.get('cmd') == 'score_windows':
                proposals, batch_stats = score_windows_with_stats(
                    model, device, payload.get('payloads', [])
                )
                emit(
                    {
                        'status': 'ok',
                        'proposals': proposals,
                        'batch_stats': batch_stats,
                    }
                )
            else:
                proposal = score_window(model, device, payload)
                emit({'status': 'ok', 'proposal': proposal})
        except Exception as exc:
            emit({'status': 'error', 'error': str(exc)})
            raise


if __name__ == '__main__':
    main()
