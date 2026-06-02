import argparse
import asyncio
import faulthandler
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LMDEPLOY_SOURCE = os.getenv('SDAR_LMDEPLOY_SOURCE', os.path.join(REPO_ROOT, 'lmdeploy'))
OPENCOMPASS_SOURCE = os.path.join(REPO_ROOT, 'evaluation', 'opencompass')
if os.path.isdir(os.path.join(LMDEPLOY_SOURCE, 'lmdeploy')):
    sys.path.insert(0, LMDEPLOY_SOURCE)
if os.path.isdir(OPENCOMPASS_SOURCE):
    sys.path.insert(0, OPENCOMPASS_SOURCE)

from opencompass.models.lmdeploy_gap_remask import LMDeployGapRemaskwithChatTemplate


def main() -> None:
    parser = argparse.ArgumentParser(description='Single-prompt LMDeploy history rollback smoke test.')
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument(
        '--prompt',
        default=(
            "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast and bakes muffins "
            "with 4 more. She sells the rest at the farmers market for $2 per egg. "
            "How much money does she make every day? Please reason step by step, "
            "and put your final answer within \\\\boxed{}."
        ),
    )
    args = parser.parse_args()
    faulthandler.enable(file=sys.stderr)
    faulthandler.dump_traceback_later(90, repeat=False, file=sys.stderr)

    model = LMDeployGapRemaskwithChatTemplate(
        path=os.path.abspath(args.model_path),
        model_kwargs=dict(
            tp=1,
            dtype='float16',
            dllm_block_length=4,
            dllm_denoising_steps=4,
            dllm_unmasking_strategy='low_confidence_dynamic',
            dllm_confidence_threshold=0.95,
            gap_remask_threshold=0.3,
            gap_remask_start_block=0,
            commit_window_blocks=4,
            commit_budget_tokens=4,
            repair_window_blocks=3,
            max_repair_tokens=3,
            net_growth_tokens=1,
            policy_temperature=0.0,
        ),
        generation_kwargs=dict(
            top_p=0.95,
            top_k=50,
            temperature=1.0,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
        ),
    )
    orig_generate = model.pipe.async_engine.generate

    async def traced_generate(*gen_args, **gen_kwargs):
        async for item in orig_generate(*gen_args, **gen_kwargs):
            print(
                'ASYNC_GENERATE_YIELD',
                f'finish_reason={item.finish_reason}',
                f'generate_token_len={item.generate_token_len}',
                f'token_ids_len={len(item.token_ids or [])}',
                file=sys.stderr,
                flush=True,
            )
            yield item
        print('ASYNC_GENERATE_DONE', file=sys.stderr, flush=True)

    model.pipe.async_engine.generate = traced_generate
    try:
        print('SMOKE_GENERATE_BEGIN', file=sys.stderr, flush=True)
        outputs = model.generate([args.prompt], max_out_len=args.max_new_tokens)
        print('SMOKE_GENERATE_DONE', file=sys.stderr, flush=True)
        print(outputs[0], flush=True)
    finally:
        print('SMOKE_CLOSE_BEGIN', file=sys.stderr, flush=True)
        model.close()
        print('SMOKE_CLOSE_DONE', file=sys.stderr, flush=True)
        faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()
