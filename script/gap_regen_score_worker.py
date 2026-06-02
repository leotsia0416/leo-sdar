import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM


def emit(message):
    sys.stdout.write(json.dumps(message, ensure_ascii=True) + '\n')
    sys.stdout.flush()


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
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    if not device_name.startswith('cuda'):
        model.to(device_name)
    model.eval()
    if not hasattr(model, 'gap_remask_head'):
        raise RuntimeError('gap_remask_head is missing on scorer model')
    return model, torch.device(device_name)


@torch.no_grad()
def score_window(model, device, payload):
    prompt_ids = torch.tensor(payload['prompt_ids'], dtype=torch.long, device=device)
    generated_ids = torch.tensor(payload['generated_ids'], dtype=torch.long, device=device)
    block_length = int(payload['block_length'])
    threshold = float(payload['threshold'])
    start_block = int(payload['start_block'])
    interval_blocks = max(1, int(payload['interval_blocks']))
    window_blocks = max(1, int(payload.get('window_blocks', 1)))
    max_tokens_per_block = max(0, int(payload.get('max_tokens_per_block', 0)))

    num_generated = int(generated_ids.numel())
    if num_generated < block_length:
        return None

    num_generated_blocks = num_generated // block_length
    if num_generated_blocks <= 0:
        return None
    last_block_idx = num_generated_blocks - 1
    first_block_idx = max(0, last_block_idx - window_blocks + 1)

    full_ids = torch.cat([prompt_ids, generated_ids], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(full_ids, device=device)
    outputs = model(
        full_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    )
    hidden_states = outputs.hidden_states[-1][0]
    remask_probs = torch.sigmoid(model.gap_remask_head(hidden_states).squeeze(-1))

    triggered_blocks = []
    total_proposed_tokens = 0
    best_score = 0.0
    for generated_block_idx in range(first_block_idx, last_block_idx + 1):
        if generated_block_idx < start_block:
            continue
        if (generated_block_idx - start_block) % interval_blocks != 0:
            continue
        start_abs = int(prompt_ids.numel()) + generated_block_idx * block_length
        end_abs = start_abs + block_length
        block_probs = remask_probs[start_abs:end_abs]
        candidate_mask = block_probs.ge(threshold)
        if max_tokens_per_block > 0 and candidate_mask.any():
            topk = min(max_tokens_per_block, block_length)
            top_vals, top_idx = block_probs.topk(topk)
            top_mask = torch.zeros_like(candidate_mask)
            top_mask.scatter_(0, top_idx, top_vals.ge(threshold))
            candidate_mask &= top_mask
        proposed_tokens = int(candidate_mask.sum().item())
        best_score = max(best_score, float(block_probs.max().item()))
        if proposed_tokens <= 0:
            continue
        total_proposed_tokens += proposed_tokens
        triggered_blocks.append(
            {
                'generated_block_idx': generated_block_idx,
                'proposed_tokens': proposed_tokens,
                'best_score': float(block_probs.max().item()),
            }
        )

    if not triggered_blocks:
        return {
            'window_first_block_idx': first_block_idx,
            'window_last_block_idx': last_block_idx,
            'triggered_blocks': [],
            'proposed_tokens': 0,
            'best_score': best_score,
        }

    return {
        'window_first_block_idx': first_block_idx,
        'window_last_block_idx': last_block_idx,
        'triggered_blocks': triggered_blocks,
        'proposed_tokens': total_proposed_tokens,
        'best_score': best_score,
    }


def main():
    try:
        model, device = load_model()
    except Exception as exc:
        emit({'status': 'error', 'error': str(exc)})
        raise

    emit({'status': 'ready', 'device': str(device)})
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        payload = json.loads(raw_line)
        if payload.get('cmd') == 'shutdown':
            emit({'status': 'ok', 'shutdown': True})
            return
        try:
            proposal = score_window(model, device, payload)
            emit({'status': 'ok', 'proposal': proposal})
        except Exception as exc:
            emit({'status': 'error', 'error': str(exc)})
            raise


if __name__ == '__main__':
    main()
