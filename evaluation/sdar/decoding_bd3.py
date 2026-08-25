# flake8: noqa
# yapf: disable
import atexit
import json
import logging
import os
import time
import types
from typing import Dict, List, Optional, Union

from einops import rearrange
import torch
import numpy as np
from torch.nn import functional as F

# This file contains the original SDAR block-diffusion decoder that used to
# live inside an OpenCompass model adapter.  Evaluation is CUDA-only, so the
# adapter framework and its NPU-specific dispatch hook are intentionally not
# dependencies of the decoder anymore.
PromptType = Union[list, str]


def get_logger():
    return logging.getLogger("sdar.evaluation")


def is_npu_available() -> bool:
    return False


class BaseModel:
    pass


class APITemplateParser:
    def __init__(self, meta_template=None):
        self.meta_template = meta_template


## bd3 generation
import torch
from torch import block_diag
from torch.nn import functional as F
import numpy as np
from transformers.cache_utils import (
    Cache,
    DynamicCache,
)


def _patch_block_diffusion_3d_mask(model):
    inner_model = getattr(model, 'model', None)
    if inner_model is None or not hasattr(inner_model, '_update_causal_mask'):
        return
    if getattr(inner_model, '_sdar_block_diffusion_mask_patched', False):
        return

    original_update_causal_mask = inner_model._update_causal_mask

    def patched_update_causal_mask(
        self,
        attention_mask,
        input_tensor,
        cache_position,
        past_key_values,
        output_attentions=False,
    ):
        # OpenCompass block-diffusion wrappers pass a [B, Q, K] mask that
        # already encodes the latest-block visibility pattern. Reinterpreting
        # it as a 2D padding mask corrupts the diffusion attention layout.
        if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 3:
            return attention_mask
        return original_update_causal_mask(
            attention_mask,
            input_tensor,
            cache_position,
            past_key_values,
            output_attentions,
        )

    inner_model._update_causal_mask = types.MethodType(
        patched_update_causal_mask, inner_model
    )
    inner_model._sdar_block_diffusion_mask_patched = True


def _is_allocation_failure(exc: BaseException) -> bool:
    message = str(exc)
    markers = (
        'Cannot allocate memory',
        "can't allocate memory",
        'unable to mmap',
        'std::bad_alloc',
    )
    return any(marker in message for marker in markers)


def _normalize_dispatch_device_map(device_map):
    if device_map == 'cuda':
        if torch.cuda.is_available():
            return {'': f'cuda:{torch.cuda.current_device()}'}
        return {'': 'cpu'}
    if device_map == 'npu':
        return {'': 'npu'}
    return device_map


def _should_fallback_variable_length_batch(tokens):
    attention_mask = tokens.get('attention_mask')
    if attention_mask is None or attention_mask.dim() != 2 or attention_mask.shape[0] <= 1:
        return False
    prompt_lengths = attention_mask.sum(dim=1)
    return bool((prompt_lengths != prompt_lengths[0]).any().item())


def _prepare_block_diffusion_batch(prompt, mask_id, gen_length, block_length, device):
    input_ids = prompt['input_ids'].to(device)
    batch_size, prompt_length = input_ids.shape

    attention_mask = prompt.get('attention_mask')
    if attention_mask is None:
        attention_mask = torch.ones((batch_size, prompt_length), dtype=torch.long, device=device)
    else:
        attention_mask = attention_mask.to(device)
    prompt_lengths = attention_mask.sum(dim=1, dtype=torch.long)

    num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
    total_length = num_blocks * block_length

    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device), diagonal=0)
    block_diffusion_attention_mask = (
        block_mask.repeat_interleave(block_length, dim=0)
        .repeat_interleave(block_length, dim=1)
        .unsqueeze(0)
        .unsqueeze(1)
        .expand(batch_size, -1, -1, -1)
        .clone()
    )

    valid_positions = torch.ones(
        (batch_size, total_length),
        dtype=block_diffusion_attention_mask.dtype,
        device=device,
    )
    valid_positions[:, :prompt_length] = attention_mask.to(block_diffusion_attention_mask.dtype)
    block_diffusion_attention_mask *= valid_positions[:, None, None, :]
    block_diffusion_attention_mask *= valid_positions[:, None, :, None]

    invalid_prefix = attention_mask.eq(0)
    if invalid_prefix.any():
        batch_idx, q_idx = invalid_prefix.nonzero(as_tuple=True)
        block_diffusion_attention_mask[batch_idx, 0, q_idx, q_idx] = 1

    position_ids = torch.zeros((batch_size, total_length), dtype=torch.long, device=device)
    prefix_positions = attention_mask.cumsum(dim=1, dtype=torch.long) - 1
    prefix_positions.masked_fill_(attention_mask.eq(0), 0)
    position_ids[:, :prompt_length] = prefix_positions
    if total_length > prompt_length:
        generation_offsets = torch.arange(total_length - prompt_length, dtype=torch.long, device=device).unsqueeze(0)
        position_ids[:, prompt_length:] = prompt_lengths.unsqueeze(1) + generation_offsets

    x = torch.full((batch_size, total_length), mask_id, dtype=torch.long, device=device)
    x[:, :prompt_length] = input_ids.clone()

    return (
        input_ids,
        prompt_length,
        total_length,
        block_diffusion_attention_mask,
        position_ids,
        x,
    )


def _append_jsonl_record(output_path: str, record: dict, logger=None):
    if not output_path:
        return
    try:
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    except Exception as exc:  # pragma: no cover - diagnostics only
        if logger is not None:
            logger.warning(f'Failed to append jsonl record to {output_path}: {exc}')


def _install_forward_counter(model, logger, model_path: Optional[str] = None):
    if getattr(model, '_sdar_forward_counter_installed', False):
        return

    output_path = os.getenv('SDAR_FORWARD_COUNT_PATH', '').strip()
    model._sdar_forward_count = 0
    original_forward = model.forward

    def counted_forward(self, *args, **kwargs):
        self._sdar_forward_count = int(getattr(self, '_sdar_forward_count', 0)) + 1
        return original_forward(*args, **kwargs)

    model.forward = types.MethodType(counted_forward, model)
    model._sdar_forward_counter_installed = True

    if not output_path:
        return

    def dump_forward_count():
        record = {
            'pid': os.getpid(),
            'model_path': model_path,
            'model_class': model.__class__.__name__,
            'forward_calls': int(getattr(model, '_sdar_forward_count', 0)),
        }
        _append_jsonl_record(output_path, record, logger=logger)

    atexit.register(dump_forward_count)
    if logger is not None:
        logger.info(f'Forward counter enabled: {output_path}')

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise

def top_k_logits(logits, k):
    """ 保留概率最大的k个值，其他的设为-inf以屏蔽 """
    if k <= 0:
        return logits
    else:
        values, _ = torch.topk(logits, k)
        min_values = values[..., -1, None]
        return torch.where(logits < min_values, torch.full_like(logits, float('-inf')), logits)

def top_p_logits(logits, p):
    """ nucleus sampling: 保留累积概率大于p的前几个token，其他设为-inf """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # 获得大于p的第一个index并截断
    sorted_mask = cumulative_probs > p
    # 保证至少保留一个token
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False
    mask_indices = torch.scatter(torch.full_like(logits, False, dtype=torch.bool),
                                 -1, sorted_indices, sorted_mask)
    logits = logits.masked_fill(mask_indices, float('-inf'))
    return logits

def sample_with_temperature_topk_topp(logits, temperature=1.0, top_k=0, top_p=1.0):
    orig_shape = logits.shape[:-1]    # [batch, block]
    vocab_size = logits.shape[-1]

    logits = logits.reshape(-1, vocab_size)  # [batch*block, vocab]

    if temperature <= 0:
        ori_probs = F.softmax(logits, dim=-1)
        token = torch.argmax(logits, dim=-1, keepdim=True)
        token_prob = torch.gather(ori_probs, -1, token)
        return token.view(*orig_shape), token_prob.view(*orig_shape)

    # 1️⃣ 原始概率：先应用温度，然后 softmax
    logits = logits / temperature if temperature != 1.0 else logits
    ori_probs = F.softmax(logits, dim=-1)  # 用于置信度排序

    # 2️⃣ 再做 top-k / top-p 筛选用于采样
    if top_k > 0:
        logits = top_k_logits(logits, top_k)
    if top_p < 1.0:
        logits = top_p_logits(logits, top_p)

    probs = F.softmax(logits, dim=-1)
    assert probs.dim() == 2

    # 3️⃣ multinomial 采样
    token = torch.multinomial(probs, num_samples=1)  # [batch*block, 1]

    # 4️⃣ 获取 token 在原始概率分布里的概率
    token_prob = torch.gather(ori_probs, -1, token)

    return token.view(*orig_shape), token_prob.view(*orig_shape)

def get_num_transfer_tokens(block_length, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    base = block_length // steps
    remainder = block_length % steps

    num_transfer_tokens = torch.zeros(steps, dtype=torch.int64) + base
    num_transfer_tokens[:remainder] += 1

    return num_transfer_tokens


def _build_stop_token_sequences(stop_words, tokenizer):
    stop_sequences = []
    for stop in stop_words:
        sequence = tokenizer.encode(stop, add_special_tokens=False)
        if sequence:
            stop_sequences.append(sequence)
    return stop_sequences


def _match_stop_sequences(token_ids: torch.LongTensor, stop_sequences) -> torch.BoolTensor:
    matches = torch.zeros(token_ids.shape[0], dtype=torch.bool, device=token_ids.device)
    if token_ids.numel() == 0 or not stop_sequences:
        return matches

    for sequence in stop_sequences:
        seq_len = len(sequence)
        if seq_len == 0:
            continue
        if seq_len == 1:
            matches |= token_ids.eq(sequence[0]).any(dim=1)
            continue
        if token_ids.shape[1] < seq_len:
            continue
        sequence_tensor = token_ids.new_tensor(sequence)
        windows = token_ids.unfold(1, seq_len, 1)
        matches |= windows.eq(sequence_tensor).all(dim=-1).any(dim=1)

    return matches

@torch.no_grad()
def block_diffusion_generate(
    model,
    tokenizer,
    prompt,
    mask_id,
    gen_length=128,
    block_length=8,
    denoising_steps=8, 
    temperature=0.,
    top_k=0,
    top_p=1.0,
    remasking='low_confidence',
    threshold=1.0,
    stopping_criteria_sequences=None,
    return_stats=False):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        denoising_steps: Sampling steps, less than or equal to block_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK]
    '''

    input_ids, prompt_length, total_length, block_diffusion_attention_mask, position_ids, x = (
        _prepare_block_diffusion_batch(prompt, mask_id, gen_length, block_length, model.device)
    )
    past_key_values = DynamicCache()
    num_blocks = total_length // block_length
    prefill_forward_calls = 0
    decode_forward_calls = 0
    generated_blocks = 0

    # calculate prefill_length
    prefill_blocks = input_ids.shape[1] // block_length
    prefill_length = prefill_blocks * block_length

    # prefill stage
    if prefill_length > 0:
        # 预填充阶段，计算得到 kv cache
        cur_x = x[:, :prefill_length]
        cur_attn_mask = block_diffusion_attention_mask[:, :, :prefill_length, :prefill_length]
        cur_position_ids = position_ids[:, :prefill_length]
        _ = model(
            input_ids=cur_x,
            attention_mask=cur_attn_mask,
            position_ids=cur_position_ids,
            past_key_values=past_key_values, # 这是一个全局变量
            use_cache=True,
            store_kv=True)
        prefill_forward_calls += 1

    # generate output recursively
    assert block_length % denoising_steps == 0 and block_length >= denoising_steps
    num_transfer_tokens = get_num_transfer_tokens(block_length, denoising_steps)
    end_generate = False
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=x.device)
    for num_block in range(prefill_blocks, num_blocks):
        generated_blocks += 1
        cur_x = x[:, num_block * block_length: (num_block + 1) * block_length]
        cur_attn_mask = block_diffusion_attention_mask[
            :,
            :,
            num_block * block_length: (num_block + 1) * block_length,
            :(num_block + 1) * block_length,
        ]
        cur_position_ids = position_ids[:, num_block * block_length: (num_block + 1) * block_length]
        for i in range(denoising_steps + 1): # 有一步需要专门用于缓存 kv cache，后续可以优化掉
            mask_index = (cur_x == mask_id)
            if mask_index.sum() == 0:
                _ = model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    position_ids=cur_position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=True)
                decode_forward_calls += 1
                break
            else:
                logits = model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    position_ids=cur_position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=False).logits
                decode_forward_calls += 1

                logits_with_noise = add_gumbel_noise(
                    logits, temperature=temperature)
                # x0 = torch.argmax(logits_with_noise, dim=-1)

                if remasking == 'low_confidence':
                    # p = F.softmax(logits, dim=-1)
                    # x0_p = torch.squeeze(
                    #     torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)  # b, l
                    x0, x0_p = sample_with_temperature_topk_topp(
                        logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p
                    )
                elif remasking == 'random':
                    x0 = torch.argmax(logits_with_noise, dim=-1)
                    x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
                else:
                    raise NotImplementedError(remasking)

                x0 = torch.where(mask_index, x0, cur_x)
                if threshold < 1.0:
                    # 动态解码过程
                    confidence = torch.where(mask_index, x0_p, -np.inf)
                    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)

                    for j in range(confidence.shape[0]):
                        # 找到满足置信度阈值的token
                        high_conf_mask = confidence[j] > threshold
                        num_high_confidence = high_conf_mask.sum()

                        if num_high_confidence >= num_transfer_tokens[i]:
                            # 如果高置信度数量已经超过或等于num_transfer_tokens，直接使用这些token
                            transfer_index[j] = high_conf_mask
                        else:
                            # 当高置信度tokens数量不够时，直接简单地从整体confidence中选取topk即可
                            _, idx = torch.topk(confidence[j], num_transfer_tokens[i])
                            transfer_index[j, idx] = True
                else:
                    # 静态解码过程
                    confidence = torch.where(mask_index, x0_p, -np.inf)

                    transfer_index = torch.zeros_like(
                        x0, dtype=torch.bool, device=x0.device)
                    for j in range(confidence.shape[0]):
                        _, select_index = torch.topk(
                            confidence[j], k=num_transfer_tokens[i])
                        transfer_index[j, select_index] = True

                cur_x[transfer_index] = x0[transfer_index]

        x[:, num_block * block_length: (num_block + 1) * block_length] = cur_x
        if stopping_criteria_sequences:
            generated_prefix = x[:, prompt_length: (num_block + 1) * block_length]
            finished |= _match_stop_sequences(generated_prefix, stopping_criteria_sequences)
            end_generate = bool(finished.all().item())
        if end_generate:
            break

    if not return_stats:
        return x

    stats = {
        'prefill_forward_calls': int(prefill_forward_calls),
        'decode_forward_calls': int(decode_forward_calls),
        'total_generation_forward_calls': int(prefill_forward_calls + decode_forward_calls),
        'generated_blocks': int(generated_blocks),
        'generated_token_slots': int(max(0, generated_blocks - prefill_blocks) * block_length),
        'prefill_blocks': int(prefill_blocks),
        'num_blocks_total': int(num_blocks),
        'block_length': int(block_length),
        'gen_length': int(gen_length),
        'denoising_steps': int(denoising_steps),
        'threshold': float(threshold),
        'remasking': remasking,
        'stopped_early': bool(end_generate),
    }
    return x, stats


def forward_add_noise(
    input_ids: torch.Tensor, #(b, l)
    eps: float,
    mask_token: int,
    ignore_index: int = -100
):
    bsz, length = input_ids.shape
    t = torch.rand(bsz, device=input_ids.device)  # U[0,1]
    p_mask = (1 - eps) * t + eps  # avoid devision by zero
    p_mask = p_mask[:, None].repeat(1, length)
    # True is masked
    masked_indices = torch.rand(
        (bsz, length), device=input_ids.device) < p_mask
    # `noisy_inputs.shape` is same as `input_ids`, some tokens are replaced by `mask_token`
    noisy_inputs = torch.where(masked_indices, mask_token, input_ids)
    # 需要被预测的 labels, 对应的地方变为 -100
    masked_labels = torch.where(masked_indices, input_ids, ignore_index)
    return noisy_inputs, masked_labels, p_mask  # minibsz, length

def _get_stopping_criteria(stop_words, tokenizer, batch_size):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class MultiTokenEOSCriteria(StoppingCriteria):
        """Criteria to stop on the specified multi-token sequence."""

        def __init__(self, stop_words: List[str], tokenizer, batch_size: int):
            self.done_tracker = [False] * batch_size
            self.stop_words, self.max_sequence_id_len = [], 0
            for s in stop_words:
                self.stop_words.append(s)
                sequence_ids = tokenizer.encode(s, add_special_tokens=False)
                self.max_sequence_id_len = max(self.max_sequence_id_len, len(sequence_ids))
            self.tokenizer = tokenizer

        def __call__(self, input_ids, scores, **kwargs) -> bool:
            # compare the last len(stop) tokens
            lookback_ids_batch = input_ids[:, -self.max_sequence_id_len:]
            lookback_tokens_batch = self.tokenizer.batch_decode(lookback_ids_batch)
            for i, done in enumerate(self.done_tracker):
                if done:
                    continue
                self.done_tracker[i] = any(s in lookback_tokens_batch[i] for s in self.stop_words)
            return False not in self.done_tracker

    c = MultiTokenEOSCriteria(stop_words, tokenizer, batch_size)
    return StoppingCriteriaList([c])

def _get_possible_max_seq_len(max_seq_len, path):
    if max_seq_len is not None:
        return max_seq_len

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    possible_keys = [
        'max_position_embeddings',
        'seq_length',
        'model_max_length',
        'max_sequence_length'
    ]
    for k in possible_keys:
        if hasattr(config, k):
            return getattr(config, k)
    raise ValueError('max_seq_len is not provided and cannot be inferred from the model config.')


def _convert_chat_messages(inputs, merge_role=True, skip_empty_prompt=True):
    outputs = []
    for _input in inputs:
        messages = []
        if isinstance(_input, str):
            messages.append({'role': 'user', 'content': _input})
        else:
            for item in _input:
                if skip_empty_prompt and not item['prompt']:
                    continue
                role = {
                    'HUMAN': 'user',
                    'BOT': 'assistant',
                    'SYSTEM': 'system',
                }[item['role']]
                messages.append({'role': role, 'content': item['prompt']})

        if merge_role:
            merged_messages = []
            for item in messages:
                if merged_messages and merged_messages[-1]['role'] == item['role']:
                    merged_messages[-1]['content'] += '\n' + item['content']
                else:
                    merged_messages.append(item)
            messages = merged_messages

        outputs.append(messages)
    return outputs


def _format_with_fast_chat_template(inputs: List[str], name: str='vicuna'):
    try:
        from fastchat.model import get_conversation_template
    except ImportError:
        raise ModuleNotFoundError('fastchat not found. Please install with\npip install "fschat[model_worker,webui]"')

    outputs = []
    for _input in inputs:
        template = get_conversation_template(name)
        for item in _input:
            if item['role'] == 'user':
                template.append_message(template.roles[0], item['content'])
            elif item['role'] == 'assistant':
                template.append_message(template.roles[1], item['content'])
            elif item['role'] == 'system':
                continue
            else:
                raise ValueError(f"Unknown role {item['role']}")
        template.append_message(template.roles[1], None)
        outputs.append(template.get_prompt())
    return outputs


def _get_meta_template(meta_template):
    default_meta_template = dict(
        round=[
            dict(role='HUMAN', api_role='HUMAN'),
            # XXX: all system roles are mapped to human in purpose
            dict(role='SYSTEM', api_role='HUMAN'),
            dict(role='BOT', api_role='BOT', generate=True),
        ]
    )
    return APITemplateParser(meta_template or default_meta_template)


def _set_model_kwargs_torch_dtype(model_kwargs):
    import torch
    if 'torch_dtype' not in model_kwargs:
        torch_dtype = torch.float16
    else:
        torch_dtype = {
            'torch.float16': torch.float16,
            'torch.bfloat16': torch.bfloat16,
            'torch.float': torch.float,
            'auto': 'auto',
            'None': None,
        }.get(model_kwargs['torch_dtype'])
    if torch_dtype is not None:
        model_kwargs['torch_dtype'] = torch_dtype
    return model_kwargs


class BD3withChatTemplate(BaseModel):
    """Model wrapper for bd3 models designed for chat.

    Args:
        mode (str, optional): The method of input truncation when input length
            exceeds max_seq_len. 'mid' represents the part of input to
            truncate. Defaults to 'none'.
    """

    def __init__(self,
                 path: str,
                 weights_path: Optional[str] = None,
                 model_kwargs: dict = dict(),
                 tokenizer_path: Optional[str] = None,
                 tokenizer_kwargs: dict = dict(),
                 peft_path: Optional[str] = None,
                 peft_kwargs: dict = dict(),
                 tokenizer_only: bool = False,
                 generation_kwargs: dict = dict(),
                 max_seq_len: Optional[int] = None,
                 meta_template: Optional[Dict] = None,
                 pad_token_id: Optional[int] = None,
                 fastchat_template: Optional[str] = None,
                 stop_words: Optional[str] = [],
                 mode: str = 'none',
                 **other_kwargs):

        self.logger = get_logger()
        self.path = path
        self.weights_path = weights_path or path
        self.tokenizer_only = tokenizer_only
        self.template_parser = _get_meta_template(meta_template)
        self.max_seq_len = _get_possible_max_seq_len(max_seq_len, path)
        self._load_tokenizer(tokenizer_path or path, tokenizer_kwargs, pad_token_id)
        if not tokenizer_only:
            self._load_model(
                path=path,
                weights_path=self.weights_path,
                kwargs=model_kwargs,
                peft_path=peft_path,
                peft_kwargs=peft_kwargs,
            )
        self.generation_kwargs = generation_kwargs
        self.fastchat_template = fastchat_template
        self.stop_words = list(set(stop_words + self._get_potential_stop_words(path)))
        assert mode in ['none', 'mid']
        self.mode = mode
        self.logger.info(f'using stop words: {self.stop_words}')

        for k, v in other_kwargs.items():
            if v is not None:
                self.logger.warning(f'Unused argument {k}={v}')

    def _load_tokenizer(self, path: Optional[str], kwargs: dict, pad_token_id: Optional[int] = None):
        from transformers import AutoTokenizer, GenerationConfig

        DEFAULT_TOKENIZER_KWARGS = dict(padding_side='left', truncation_side='left', trust_remote_code=True)
        tokenizer_kwargs = DEFAULT_TOKENIZER_KWARGS
        tokenizer_kwargs.update(kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **tokenizer_kwargs)

        # A patch for some models without pad_token_id
        if pad_token_id is not None:
            if self.tokenizer.pad_token_id is None:
                self.logger.debug(f'Using {pad_token_id} as pad_token_id')
            elif self.tokenizer.pad_token_id != pad_token_id:
                self.logger.warning(f'pad_token_id is not consistent. Using {pad_token_id} as pad_token_id')
            self.tokenizer.pad_token_id = pad_token_id
            return
        if self.tokenizer.pad_token_id is not None:
            return
        self.logger.warning('pad_token_id is not set for the tokenizer.')
        generation_config = GenerationConfig.from_pretrained(path)
        if generation_config.pad_token_id is not None:
            self.logger.warning(f'Using {generation_config.pad_token_id} as pad_token_id.')
            self.tokenizer.pad_token_id = generation_config.pad_token_id
            return
        if self.tokenizer.eos_token_id is not None:
            self.logger.warning(f'Using eos_token_id {self.tokenizer.eos_token_id} as pad_token_id.')
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            return
        raise ValueError('pad_token_id is not set for this tokenizer. Please set `pad_token_id={PAD_TOKEN_ID}` in model_cfg.')

    def _load_model(
        self,
        path: str,
        weights_path: str,
        kwargs: dict,
        peft_path: Optional[str] = None,
        peft_kwargs: dict = dict(),
    ):
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

        DEFAULT_MODEL_KWARGS = dict(device_map='cuda', trust_remote_code=True)
        model_kwargs = DEFAULT_MODEL_KWARGS
        model_kwargs.update(kwargs)
        model_kwargs = _set_model_kwargs_torch_dtype(model_kwargs)
        self.logger.debug(f'using model_kwargs: {model_kwargs}')
        if is_npu_available():
            model_kwargs['device_map'] = 'npu'

        def load_via_dispatch(auto_cls):
            from accelerate import load_checkpoint_and_dispatch

            config = AutoConfig.from_pretrained(
                path,
                trust_remote_code=model_kwargs.get('trust_remote_code', True),
            )
            from_config_kwargs = {}
            if 'torch_dtype' in model_kwargs:
                from_config_kwargs['torch_dtype'] = model_kwargs['torch_dtype']
            # Transformers imports its flex-attention integration while the
            # remote SDAR class is constructed.  Importing torch._dynamo for
            # the first time inside a meta-device context makes PyTorch 2.8
            # create Dynamo's probe tensors on meta and triggers a circular
            # initialization.  Load it once on the normal device first.
            import torch._dynamo  # noqa: F401
            with torch.device('meta'):
                model = auto_cls.from_config(
                    config,
                    trust_remote_code=model_kwargs.get('trust_remote_code', True),
                    **from_config_kwargs,
                )
            if hasattr(model, 'tie_weights'):
                model.tie_weights()
            dispatch_kwargs = dict(
                device_map=_normalize_dispatch_device_map(model_kwargs.get('device_map', 'cuda')),
            )
            if 'torch_dtype' in model_kwargs:
                dispatch_kwargs['dtype'] = model_kwargs['torch_dtype']
            return load_checkpoint_and_dispatch(model, weights_path, **dispatch_kwargs)

        if os.path.abspath(weights_path) != os.path.abspath(path):
            # Build the architecture and all non-persistent buffers from the
            # canonical repository model first, then replace only its tensor
            # state from the selected checkpoint.  Constructing this custom
            # model entirely on `meta` leaves rotary-cache buffers without a
            # checkpoint entry, so dispatching that model cannot materialize
            # every buffer.
            try:
                self.model = AutoModelForCausalLM.from_pretrained(path, **model_kwargs)
            except ValueError:
                self.model = AutoModel.from_pretrained(path, **model_kwargs)
            from accelerate import load_checkpoint_in_model
            checkpoint_kwargs = dict(
                device_map=_normalize_dispatch_device_map(model_kwargs.get('device_map', 'cuda')),
            )
            if 'torch_dtype' in model_kwargs:
                checkpoint_kwargs['dtype'] = model_kwargs['torch_dtype']
            load_checkpoint_in_model(
                self.model,
                weights_path,
                **checkpoint_kwargs,
            )
        else:
            try:
                self.model = AutoModelForCausalLM.from_pretrained(path, **model_kwargs)
            except RuntimeError as exc:
                if _is_allocation_failure(exc):
                    self.logger.warning(
                        'Falling back to accelerate meta-init loading after allocation failure: '
                        f'{exc}'
                    )
                    self.model = load_via_dispatch(AutoModelForCausalLM)
                else:
                    raise
            except MemoryError as exc:
                self.logger.warning(
                    'Falling back to accelerate meta-init loading after MemoryError: '
                    f'{exc}'
                )
                self.model = load_via_dispatch(AutoModelForCausalLM)
            except ValueError:
                try:
                    self.model = AutoModel.from_pretrained(path, **model_kwargs)
                except RuntimeError as exc:
                    if _is_allocation_failure(exc):
                        self.logger.warning(
                            'Falling back to accelerate meta-init loading after allocation failure: '
                            f'{exc}'
                        )
                        self.model = load_via_dispatch(AutoModel)
                    else:
                        raise
                except MemoryError as exc:
                    self.logger.warning(
                        'Falling back to accelerate meta-init loading after MemoryError: '
                        f'{exc}'
                    )
                    self.model = load_via_dispatch(AutoModel)

        if peft_path is not None:
            from peft import PeftModel
            peft_kwargs['is_trainable'] = False
            self.model = PeftModel.from_pretrained(self.model, peft_path, **peft_kwargs)

        print(f"model configs:\n{self.model.config}")
        print(f"model 参数类型: {next(self.model.parameters()).dtype}")
        self.model._sdar_weights_path = str(weights_path)
        self.model.eval()
        _patch_block_diffusion_3d_mask(self.model)
        _install_forward_counter(self.model, self.logger, model_path=weights_path)
        self.model.generation_config.do_sample = False

    def get_ppl_tokenwise(self, inputs: List[str], label: List[List[int]], mask_length: Optional[List[int]] = None) -> List[float]:
        """Get inference-ppl per token given a list of inputs and label.

        Args:
            inputs (List[str]): A list of strings.
            label (List[List[int]]): A list of list of label, each label is a tuple of (start, end, 1)
            mask_length (Optional[List[int]]): A list of mask lengths. If
                provided, the perplexity scores will be calculated with the
                first mask_length[i] tokens masked out. It's okay to skip
                its implementation if advanced features in PPLInfernecer is
                not needed.

        Returns:
            List[float]: A list of perplexity scores.
        """
        assert self.tokenizer.pad_token
        import torch
        import torch.nn.functional as F
        pad_token_id = self.tokenizer.pad_token_id
        messages = _convert_base_messages(inputs)

        tokenize_kwargs = dict(
            return_tensors='pt',
            padding=True,
            truncation=True,
            add_special_tokens=True,
            max_length=self.max_seq_len,
        )

        self.tokenizer.padding_side = 'right'
        self.tokenizer.truncation_side = 'right'

        tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)

        tokens = {k: v.to(self.model.device) for k, v in tokens.items()}
        outputs = self.model(**tokens)[0]

        batch_size, seq_len, vocab_size = outputs.shape
        shift_logits = outputs[:, :-1, :].contiguous().float()
        shift_labels = tokens['input_ids'][:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=pad_token_id,
            reduction='none').view(batch_size, seq_len - 1)
        lens = (tokens['input_ids'] != pad_token_id).sum(-1).cpu().numpy()

        if mask_length is not None:
            import numpy as np
            mask = torch.zeros_like(shift_labels)  # [batch,seqlen]
            for i in range(len(mask)):
                for j in range(mask_length[i] - 1, len(mask[i])):
                    mask[i][j] = 1
            loss = loss * mask
            lens -= np.array(mask_length)

        loss = loss.cpu().numpy()

        decode_messages = [[self.tokenizer.decode([input_id]) for input_id in token] for token in tokens['input_ids']]
        char_messages = [[ch for ch in message] for message in messages]

        # shifted to align label and loss
        for i in range(len(decode_messages)):
            decode_messages[i] = decode_messages[i][1:]

        aggregated_label_list = [[] for _ in range(len(decode_messages))]

        tag_list = [[] for _ in range(len(decode_messages))]

        for tmp_index, label_list in enumerate(label):
            for single_label in label_list:
                left = single_label[0]
                right = single_label[1]
                for i in range(left, right):
                    aggregated_label_list[tmp_index].append(i)


        def align_sequences(seq1, seq2, sep_len):
            """
            seq1: decoded sequence from token, one token may contain multiple characters
            seq2: original separate character sequence
            """
            i, j = 0, 0
            matched_pairs = []
            while i < len(seq1) and j < len(seq2):
                word = seq1[i]
                if len(word) == 0:
                    matched_pairs.append((word, []))
                    i += 1
                    continue

                if '\ufffd' in word:
                    for _ in range(sep_len):
                        matched_pairs.append((word, [j]))
                        i += 1
                    j += 1
                    continue

                char_sequence = ''
                while j < len(seq2) and (char_sequence != word):
                    char_sequence += seq2[j]
                    if char_sequence == word:
                        matched_pairs.append((word, [k for k in range(j - len(word) + 1, j+1)]))
                        j += 1
                        break
                    elif len(char_sequence) > len(word):
                        if word == char_sequence[-len(word):]:
                            matched_pairs.append((word, [k for k in range(j - len(word) + 1, j+1)]))
                            j += 1
                            break
                        else:
                            j += 1
                    else:
                        j += 1
                i += 1

            return matched_pairs


        if 'qwen' in self.path or 'Qwen' in self.path:
            sep_len = 2
        elif 'Llama-3' in self.path:
            sep_len = 2
        elif 'Yi' in self.path:
            sep_len = 3
        elif 'Llama-2' in self.path:
            sep_len = 3
        elif 'deepseek' in self.path:
            sep_len = 2
        else:
            sep_len = 3


        matched_pairs_list = [align_sequences(decode_messages[i], char_messages[i], sep_len) for i in range(len(decode_messages))]
        for match_index, matched_pairs in enumerate(matched_pairs_list):
            for i, (word, indices) in enumerate(matched_pairs):
                for j in indices:
                    if j in aggregated_label_list[match_index]:
                        tag_list[match_index].append(i)
                        break

        inference_loss_list = []
        token_len_list = []
        for i in range(len(loss)):
            inference_loss = 0
            token_len = 0
            for j in range(len(loss[i])):
                if j in tag_list[i]:

                    inference_loss += loss[i][j]
                    print(loss[i][j])
                    token_len += 1
            inference_loss_list.append(inference_loss)
            token_len_list.append(token_len)

        return inference_loss_list, token_len_list

    def _get_potential_stop_words(self, path: Optional[str]):
        from transformers import GenerationConfig
        potential_stop_words = []
        try:
            generation_config = GenerationConfig.from_pretrained(path)
        except:
            generation_config = None
        if generation_config and hasattr(generation_config, 'eos_token_id'):
            if isinstance(generation_config.eos_token_id, int):
                potential_stop_words.append(self.tokenizer.decode(generation_config.eos_token_id))
            else:
                assert isinstance(generation_config.eos_token_id, list)
                for token_id in generation_config.eos_token_id:
                    potential_stop_words.append(self.tokenizer.decode(token_id))
        if self.tokenizer.eos_token is not None:
            potential_stop_words.append(self.tokenizer.eos_token)
        potential_stop_words = list(set(potential_stop_words))
        potential_stop_words = [s for s in potential_stop_words if s]
        return potential_stop_words

    def generate(self,
                 inputs: List[str],
                 max_out_len: int,
                 min_out_len: Optional[int] = None,
                 stopping_criteria: List[str] = [],
                #  diffusion_kwargs: dict = dict(),
                 **kwargs) -> List[str]:
        messages = _convert_chat_messages(inputs)
        batch_size = len(messages)

        tokenize_kwargs = dict(
            return_tensors='pt',
            padding=True,
            truncation=True,
            add_special_tokens=True,
            max_length=self.max_seq_len
        )

        if self.fastchat_template:
            print("进入 fastchat_template")
            messages = _format_with_fast_chat_template(messages, self.fastchat_template)
            tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)
        else:
            messages = [self.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages]
            tokenize_kwargs['add_special_tokens'] = False
            tokens = self.tokenizer.batch_encode_plus(messages, **tokenize_kwargs)

        # list of tensors
        # inputs_ids = [torch.tensor(t, device=self.model.device) for t in tokens['input_ids']]

        tokens = {k: v.to(self.model.device) for k, v in tokens.items()}

        if self.mode == 'mid':
            # Reserve space for the tokens to be generated in the future.
            max_prompt_len = self.max_seq_len - max_out_len

            # Retain the first 0.5 * max_prompt_len tokens and the last 0.5 * max_prompt_len tokens, discarding the middle ones,
            # because the prompts' questions are usually at the beginning or the end.
            # To avoid the warning:
            # This is a friendly reminder - the current text generation call will exceed the model's predefined maximum length.
            # Depending on the model, you may observe exceptions, performance degradation, or nothing at all.
            half_max_prompt_len = max_prompt_len // 2
            if half_max_prompt_len > 0 and tokens['input_ids'].shape[1] > max_prompt_len:
                for key in tokens.keys():
                    if tokens[key].shape[1] > max_prompt_len:
                        field_values = tokens[key]
                        tokens[key] = torch.cat(
                            (field_values[:, :half_max_prompt_len], field_values[:, -half_max_prompt_len:]), dim=1
                        )

        generation_kwargs = self.generation_kwargs.copy()
        generation_kwargs.update(kwargs)
        # generation_kwargs.update(diffusion_kwargs)
        stopping_criteria = list(set(stopping_criteria + self.stop_words))
        if stopping_criteria:
            generation_kwargs['stopping_criteria'] = _get_stopping_criteria(stopping_criteria, self.tokenizer, batch_size)
        if max_out_len is not None:
            generation_kwargs['max_new_tokens'] = max_out_len
        if min_out_len is not None:
            generation_kwargs['min_new_tokens'] = min_out_len
        generation_kwargs['pad_token_id'] = self.tokenizer.pad_token_id
        stopping_criteria_sequences = _build_stop_token_sequences(stopping_criteria, self.tokenizer)
        efficiency_output_path = os.getenv('SDAR_DECODE_EFFICIENCY_PATH', '').strip()
        prompt_token_counts = tokens['attention_mask'].sum(dim=1).detach().cpu().tolist()
        forward_calls_before = int(getattr(self.model, '_sdar_forward_count', 0))
        wall_time_start = time.perf_counter()
        outputs, generation_stats = block_diffusion_generate(
            self.model,
            self.tokenizer,
            tokens,
            mask_id=generation_kwargs['mask_id'],
            denoising_steps=generation_kwargs['denoising_steps'],
            gen_length=generation_kwargs['gen_length'],
            block_length=generation_kwargs['block_length'],
            temperature=generation_kwargs['temperature'],
            top_k=generation_kwargs['top_k'],
            top_p=generation_kwargs['top_p'],
            # cfg_scale=generation_kwargs['cfg_scale'],
            remasking=generation_kwargs['remasking'],
            threshold=generation_kwargs['threshold'],
            stopping_criteria_sequences=stopping_criteria_sequences,
            return_stats=True,
            )
        wall_time_sec = time.perf_counter() - wall_time_start
        forward_calls_after = int(getattr(self.model, '_sdar_forward_count', 0))
        outputs = outputs[:, tokens["input_ids"].shape[1]:]

        decodeds = self.tokenizer.batch_decode(outputs, skip_special_tokens=False)
        decodeds = [t.replace('<|MASK|>', '') for t in decodeds]
        for stop in stopping_criteria:
            decodeds = [t.split(stop)[0] for t in decodeds]
        final_output_token_counts = []
        final_output_char_counts = []
        for decoded in decodeds:
            token_ids = self.tokenizer.encode(decoded, add_special_tokens=False)
            final_output_token_counts.append(int(len(token_ids)))
            final_output_char_counts.append(int(len(decoded)))

        efficiency_record = {
            'pid': os.getpid(),
            'model_class': self.model.__class__.__name__,
            'model_path': getattr(self.model, 'name_or_path', None),
            'batch_size': int(batch_size),
            'prompts': messages,
            'prompt_token_counts': [int(v) for v in prompt_token_counts],
            'final_output_token_counts': final_output_token_counts,
            'final_output_char_counts': final_output_char_counts,
            'wall_time_sec': float(wall_time_sec),
            'forward_calls_before': int(forward_calls_before),
            'forward_calls_after': int(forward_calls_after),
            'forward_calls_batch_delta': int(forward_calls_after - forward_calls_before),
            **generation_stats,
        }
        _append_jsonl_record(efficiency_output_path, efficiency_record, logger=self.logger)
        return decodeds

    def get_token_len(self, prompt: str) -> int:
        m = _convert_chat_messages([prompt])[0]
        t = self.tokenizer.apply_chat_template(m, add_generation_prompt=True, return_dict=True)
        return len(t['input_ids'])

    def generate_from_template(self, templates: List[PromptType],
                               max_out_len: int, **kwargs):
        """Generate completion from a list of templates.

        Args:
            templates (List[PromptType]): A list of templates.
            max_out_len (int): The maximum length of the output.
        """
        inputs = self.parse_template(templates, mode='gen')
        if hasattr(self, 'sync_rank') and self.sync_rank:
            inputs = self.sync_inputs(inputs)
        return self.generate(inputs, max_out_len=max_out_len, **kwargs)

def  _convert_base_messages(inputs):
    outputs = []
    for _input in inputs:
        if isinstance(_input, str):
            outputs.append(_input)
        else:
            messages = []
            for item in _input:
                messages.append(item['prompt'])
            outputs.append(''.join(messages))
    return outputs
