from opencompass.datasets import (
    GSM8KDataset,
    MATHEvaluator,
    gsm8k_dataset_postprocess,
    math_postprocess_v2,
)
from opencompass.models import LMDeploywithChatTemplate
from opencompass.models import LMDeployGapRemaskwithChatTemplate
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask

_os = __import__('os')
_pathlib = __import__('pathlib')


def _default_num_workers() -> int:
    visible_devices = _os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if visible_devices:
        return max(1, len([x for x in visible_devices.split(',') if x.strip()]))
    return 1


def _format_threshold(threshold: float) -> str:
    return f'{threshold:.2f}'.replace('.', '_')


def _has_model_dir_metadata(path: str) -> bool:
    return _os.path.isdir(path) and _os.path.exists(_os.path.join(path, 'config.json'))


REPO_ROOT = _pathlib.Path(__file__).resolve().parents[3]
REPO_ROOT = str(REPO_ROOT)
MODEL_ROOT = _os.path.abspath(
    _os.environ.get('SDAR_MODEL_ROOT', _os.path.join(REPO_ROOT, 'Models'))
)
MODEL_NAME = _os.environ.get('SDAR_MODEL_NAME', 'SDAR-1.7B-Chat')

if 'SDAR_MODEL_PATH' in _os.environ:
    MODEL_PATH = _os.path.abspath(_os.environ['SDAR_MODEL_PATH'])
else:
    legacy_path = _os.path.join(MODEL_ROOT, 'SDAR-1.7B-Chat')
    current_metadata_path = _os.path.join(MODEL_ROOT, 'SDAR-1.7B-Chat-')
    MODEL_PATH = _os.path.abspath(
        legacy_path
        if _has_model_dir_metadata(legacy_path)
        else current_metadata_path
    )

EVAL_SCOPE = _os.environ.get('SDAR_EVAL_SCOPE', 'gsm8k').lower()
NUM_WORKERS = int(_os.environ.get('SDAR_EVAL_GPUS', _default_num_workers()))
INFER_BATCH_SIZE = int(_os.environ.get('SDAR_INFER_BATCH_SIZE', '1'))
TP = int(_os.environ.get('SDAR_LMDEPLOY_TP', '1'))
BLOCK_LENGTH = int(_os.environ.get('SDAR_BLOCK_LENGTH', '4'))
CONFIDENCE_THRESHOLD = float(_os.environ.get('SDAR_CONFIDENCE_THRESHOLD', '0.95'))
MAX_NEW_TOKENS = int(_os.environ.get('SDAR_MAX_NEW_TOKENS', '1024'))
TOP_P = float(_os.environ.get('SDAR_TOP_P', '0.95'))
TOP_K = int(_os.environ.get('SDAR_TOP_K', '50'))
TEMPERATURE = float(_os.environ.get('SDAR_TEMPERATURE', '1.0'))
ENABLE_REMASK = _os.environ.get('SDAR_ENABLE_REMASK', '0').strip().lower() in {
    '1', 'true', 'yes', 'on'
}
GAP_REMASK_THRESHOLD = float(_os.environ.get('SDAR_REMASK_THRESHOLD', '0.5'))
GAP_REMASK_START_TOKENS = int(_os.environ.get('SDAR_REMASK_START_TOKENS', '0'))
GAP_REMASK_START_BLOCK = max(0, (GAP_REMASK_START_TOKENS + BLOCK_LENGTH - 1) // BLOCK_LENGTH)
COMMIT_WINDOW_BLOCKS = int(_os.environ.get('SDAR_COMMIT_WINDOW_BLOCKS', '4'))
COMMIT_BUDGET_TOKENS = int(_os.environ.get('SDAR_COMMIT_BUDGET_TOKENS', str(BLOCK_LENGTH)))
REPAIR_WINDOW_BLOCKS = int(_os.environ.get('SDAR_REPAIR_WINDOW_BLOCKS', '8'))
MAX_REPAIR_TOKENS = int(_os.environ.get('SDAR_MAX_REPAIR_TOKENS', '3'))
NET_GROWTH_TOKENS = int(_os.environ.get('SDAR_NET_GROWTH_TOKENS', '1'))
POLICY_TEMPERATURE = float(_os.environ.get('SDAR_POLICY_TEMPERATURE', str(TEMPERATURE)))

if not _os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f'SDAR model path does not exist: {MODEL_PATH}. '
        'Set SDAR_MODEL_ROOT or SDAR_MODEL_PATH before running OpenCompass.'
    )

if not (0 < CONFIDENCE_THRESHOLD <= 1.0):
    raise ValueError('SDAR_CONFIDENCE_THRESHOLD must be in the range (0, 1].')

if EVAL_SCOPE != 'gsm8k':
    raise ValueError('eval_sdar_lmdeploy_legacy80.py only reproduces GSM8K.')

gsm8k_datasets = [
    dict(
        abbr='gsm8k',
        type=GSM8KDataset,
        path='opencompass/gsm8k',
        reader_cfg=dict(input_columns=['question'], output_column='answer'),
        infer_cfg=dict(
            prompt_template=dict(
                type=PromptTemplate,
                template=dict(
                    round=[
                        dict(
                            role='HUMAN',
                            prompt=(
                                '{question}\nPlease reason step by step, '
                                'and put your final answer within \\boxed{}.'
                            ),
                        ),
                    ],
                ),
            ),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer),
        ),
        eval_cfg=dict(
            evaluator=dict(type=MATHEvaluator, version='v2'),
            pred_postprocessor=dict(type=math_postprocess_v2),
            dataset_postprocessor=dict(type=gsm8k_dataset_postprocess),
        ),
    )
]

gsm8k_summarizer = dict(
    dataset_abbrs=[['gsm8k', 'accuracy']],
    summary_groups=[],
)

datasets = [*gsm8k_datasets]
summarizer = gsm8k_summarizer

for dataset in datasets:
    dataset['infer_cfg']['inferencer']['batch_size'] = INFER_BATCH_SIZE
    test_range = _os.environ.get('SDAR_TEST_RANGE')
    if test_range:
        dataset['reader_cfg']['test_range'] = test_range

dllm_unmasking_strategy = (
    'low_confidence_dynamic'
    if CONFIDENCE_THRESHOLD < 1.0
    else 'low_confidence_static'
)
model_abbr = (
    f'{MODEL_NAME}-b{BLOCK_LENGTH}-thr{_format_threshold(CONFIDENCE_THRESHOLD)}'
)

models = [
    dict(
        type=LMDeployGapRemaskwithChatTemplate,
        abbr=model_abbr,
        path=MODEL_PATH,
        run_cfg=dict(num_gpus=1),
        generation_kwargs=dict(
            top_p=TOP_P,
            top_k=TOP_K,
            temperature=TEMPERATURE,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
        ),
        model_kwargs=dict(
            tp=TP,
            dtype='float16',
            dllm_block_length=BLOCK_LENGTH,
            dllm_denoising_steps=BLOCK_LENGTH,
            dllm_confidence_threshold=CONFIDENCE_THRESHOLD,
            dllm_unmasking_strategy=dllm_unmasking_strategy,
            gap_remask_threshold=GAP_REMASK_THRESHOLD,
            gap_remask_start_block=GAP_REMASK_START_BLOCK,
            commit_window_blocks=COMMIT_WINDOW_BLOCKS,
            commit_budget_tokens=COMMIT_BUDGET_TOKENS,
            repair_window_blocks=REPAIR_WINDOW_BLOCKS,
            max_repair_tokens=MAX_REPAIR_TOKENS,
            net_growth_tokens=NET_GROWTH_TOKENS,
            policy_temperature=POLICY_TEMPERATURE,
        ),
    )
]

infer = dict(
    partitioner=dict(
        type=NumWorkerPartitioner,
        num_worker=NUM_WORKERS,
    ),
    runner=dict(
        type=LocalRunner,
        max_num_workers=NUM_WORKERS,
        keep_tmp_file=True,
        task=dict(type=OpenICLInferTask),
        retry=5,
    ),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner, n=1),
    runner=dict(
        type=LocalRunner,
        task=dict(type=OpenICLEvalTask, dump_details=True),
    ),
)

work_dir = _os.environ.get('SDAR_WORK_DIR', './outputs/eval-chat-sdar-legacy80')

del _default_num_workers
del _format_threshold
del _has_model_dir_metadata
del _os
del _pathlib
