import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
LMDEPLOY_SOURCE = os.getenv('SDAR_LMDEPLOY_SOURCE', os.path.join(REPO_ROOT, 'lmdeploy'))
OPENCOMPASS_SOURCE = os.path.join(REPO_ROOT, 'evaluation', 'opencompass')
if os.path.isdir(os.path.join(LMDEPLOY_SOURCE, 'lmdeploy')):
    sys.path.insert(0, LMDEPLOY_SOURCE)
if os.path.isdir(OPENCOMPASS_SOURCE):
    sys.path.insert(0, OPENCOMPASS_SOURCE)

from opencompass.models.lmdeploy_gap_remask import LMDeployGapRemaskwithChatTemplate


def load_questions(path: str, start: int, count: int) -> list[str]:
    questions = []
    with open(path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx < start:
                continue
            if len(questions) >= count:
                break
            obj = json.loads(line)
            questions.append(
                obj['question']
                + '\nPlease reason step by step, and put your final answer within \\boxed{}.'
            )
    return questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument(
        '--data-path',
        default='/home/leotsia0416/.cache/opencompass/data/gsm8k/test.jsonl',
    )
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    args = parser.parse_args()

    model = LMDeployGapRemaskwithChatTemplate(
        path=os.path.abspath(args.model_path),
        model_kwargs=dict(
            tp=1,
            dtype='float16',
            dllm_block_length=4,
            dllm_denoising_steps=4,
            dllm_unmasking_strategy='low_confidence_dynamic',
            dllm_confidence_threshold=0.95,
            gap_remask_threshold=float(os.getenv('SDAR_REMASK_THRESHOLD', '0.7')),
            gap_remask_start_block=max(
                0, int(os.getenv('SDAR_REMASK_START_TOKENS', '32')) // 4
            ),
            commit_window_blocks=4,
            commit_budget_tokens=4,
            repair_window_blocks=int(os.getenv('SDAR_REPAIR_WINDOW_BLOCKS', '3')),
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

    prompts = load_questions(args.data_path, args.start, args.count)
    try:
        for i, prompt in enumerate(prompts, start=args.start):
            t0 = time.time()
            out = model.generate([prompt], max_out_len=args.max_new_tokens)[0]
            dt = time.time() - t0
            print(
                json.dumps(
                    dict(
                        index=i,
                        elapsed_sec=round(dt, 3),
                        output_chars=len(out),
                        output_preview=out[:200],
                    ),
                    ensure_ascii=True,
                ),
                flush=True,
            )
    finally:
        model.close()


if __name__ == '__main__':
    main()
