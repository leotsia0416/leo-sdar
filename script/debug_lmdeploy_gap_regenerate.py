import json
import os
import sys


def main():
    repo_root = '/work/leotsia0416/projects/SDAR'
    oc_root = os.path.join(repo_root, 'evaluation', 'opencompass')
    os.chdir(oc_root)
    sys.path.insert(0, oc_root)

    from opencompass.models.lmdeploy_gap_regenerate import LMDeployGapRegeneratewithChatTemplate

    model_path = os.environ.get(
        'SDAR_MODEL_PATH',
        '/work/leotsia0416/projects/SDAR/checkpoint/training_173120/checkpoint-250',
    )
    prompt = os.environ.get(
        'SDAR_DEBUG_PROMPT',
        "Janet's ducks lay 16 eggs per day. She eats 3 and bakes muffins with 4. "
        'She sells the rest at $2 each. How much does she earn per day?',
    )
    max_out_len = int(os.environ.get('SDAR_MAX_NEW_TOKENS', '128'))
    block_length = int(os.environ.get('SDAR_BLOCK_LENGTH', '4'))
    confidence_threshold = float(os.environ.get('SDAR_CONFIDENCE_THRESHOLD', '0.95'))
    remask_threshold = float(os.environ.get('SDAR_REMASK_THRESHOLD', '0.80'))
    remask_interval_blocks = int(os.environ.get('SDAR_REMASK_INTERVAL_BLOCKS', '2'))
    remask_start_tokens = int(os.environ.get('SDAR_REMASK_START_TOKENS', '32'))
    remask_start_block = max(0, (remask_start_tokens + block_length - 1) // block_length)

    model = LMDeployGapRegeneratewithChatTemplate(
        path=model_path,
        model_kwargs=dict(
            tp=int(os.environ.get('SDAR_LMDEPLOY_TP', '1')),
            dtype='float16',
            dllm_block_length=block_length,
            dllm_denoising_steps=block_length,
            dllm_unmasking_strategy='low_confidence_dynamic'
            if confidence_threshold < 1.0
            else 'low_confidence_static',
            dllm_confidence_threshold=confidence_threshold,
            gap_remask_threshold=remask_threshold,
            gap_remask_interval_blocks=remask_interval_blocks,
            gap_remask_start_block=remask_start_block,
            gap_remask_prefix_guard_tokens=int(
                os.environ.get(
                    'SDAR_REMASK_PREFIX_GUARD_TOKENS',
                    str(remask_start_tokens),
                )
            ),
            gap_remask_tail_guard_blocks=int(
                os.environ.get('SDAR_REMASK_TAIL_GUARD_BLOCKS', '1')
            ),
            gap_regenerate_window_blocks=int(
                os.environ.get('SDAR_GAP_REGENERATE_WINDOW_BLOCKS', '1')
            ),
            gap_regenerate_check_interval_blocks=int(
                os.environ.get(
                    'SDAR_GAP_REGENERATE_CHECK_INTERVAL_BLOCKS',
                    os.environ.get('SDAR_REMASK_INTERVAL_BLOCKS', '1'),
                )
            ),
            gap_regenerate_max_total_rollbacks=int(
                os.environ.get('SDAR_GAP_REGENERATE_MAX_TOTAL_ROLLBACKS', '1')
            ),
            gap_regenerate_max_total_tokens=int(
                os.environ.get('SDAR_GAP_REGENERATE_MAX_TOTAL_TOKENS', '4')
            ),
            gap_regenerate_sampling_top_k=int(
                os.environ.get('SDAR_GAP_REGENERATE_SAMPLING_TOP_K', '8')
            ),
            gap_regenerate_sampling_top_p=float(
                os.environ.get('SDAR_GAP_REGENERATE_SAMPLING_TOP_P', '0.95')
            ),
            gap_regenerate_sampling_temperature=float(
                os.environ.get(
                    'SDAR_GAP_REGENERATE_SAMPLING_TEMPERATURE',
                    '0.8',
                )
            ),
            gap_regenerate_seed=int(
                os.environ.get('SDAR_GAP_REGENERATE_SEED', '20260615')
            ),
        ),
        generation_kwargs=dict(
            top_p=float(os.environ.get('SDAR_TOP_P', '0.95')),
            top_k=int(os.environ.get('SDAR_TOP_K', '50')),
            temperature=float(os.environ.get('SDAR_TEMPERATURE', '1.0')),
            do_sample=os.environ.get('SDAR_DO_SAMPLE', '').strip().lower()
            in {'1', 'true', 'yes', 'on'},
            max_new_tokens=max_out_len,
        ),
    )
    outputs = model.generate([prompt], max_out_len=max_out_len)
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
