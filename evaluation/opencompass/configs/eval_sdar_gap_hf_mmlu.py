from opencompass.datasets import MMLUDataset
from opencompass.openicl.icl_evaluator import AccwithDetailsEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import FixKRetriever
from opencompass.models import SDARGapwithChatTemplate
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask
from opencompass.utils.text_postprocessors import first_option_postprocess

_os = __import__('os')
_pathlib = __import__('pathlib')
_json = __import__('json')


def _default_num_workers() -> int:
    visible_devices = _os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if visible_devices:
        return max(1, len([x for x in visible_devices.split(',') if x.strip()]))
    return 1


def _format_threshold(threshold: float) -> str:
    return f'{threshold:.2f}'.replace('.', '_')


def _has_model_weights(model_path: str) -> bool:
    if _os.path.exists(_os.path.join(model_path, 'model.safetensors')):
        return True
    if _os.path.exists(_os.path.join(model_path, 'model.safetensors.index.json')):
        return True
    if _os.path.exists(_os.path.join(model_path, 'pytorch_model.bin')):
        return True
    if _os.path.exists(_os.path.join(model_path, 'pytorch_model.bin.index.json')):
        return True
    return any(_pathlib.Path(model_path).glob('model-*.safetensors'))


def _load_model_config(model_path: str) -> dict:
    with open(_os.path.join(model_path, 'config.json'), 'r', encoding='utf-8') as f:
        return _json.load(f)


def _config_default(model_config: dict, key: str, fallback):
    value = model_config.get(key)
    return fallback if value is None else value


REPO_ROOT = str(_pathlib.Path(__file__).resolve().parents[3])
MODEL_ROOT = _os.path.abspath(
    _os.environ.get('SDAR_MODEL_ROOT', _os.path.join(REPO_ROOT, 'Models'))
)
MODEL_NAME = _os.environ.get('SDAR_MODEL_NAME', 'SDAR-1.7B-Chat-')
MODEL_PATH = _os.path.abspath(
    _os.environ.get('SDAR_MODEL_PATH', _os.path.join(MODEL_ROOT, MODEL_NAME))
)

if not _os.path.isdir(MODEL_PATH):
    raise FileNotFoundError(
        f'SDAR model path does not exist: {MODEL_PATH}. '
        'Set SDAR_MODEL_ROOT or SDAR_MODEL_NAME before running OpenCompass.'
    )
if not _os.path.exists(_os.path.join(MODEL_PATH, 'config.json')):
    raise FileNotFoundError(f'SDAR model path is missing config.json: {MODEL_PATH}.')
if not _has_model_weights(MODEL_PATH):
    raise FileNotFoundError(f'SDAR model path is missing model weights: {MODEL_PATH}.')

MODEL_CONFIG = _load_model_config(MODEL_PATH)
NUM_WORKERS = int(_os.environ.get('SDAR_EVAL_GPUS', _default_num_workers()))
INFER_BATCH_SIZE = int(_os.environ.get('SDAR_INFER_BATCH_SIZE', '1'))
BLOCK_LENGTH = int(
    _os.environ.get('SDAR_BLOCK_LENGTH', str(_config_default(MODEL_CONFIG, 'block_size', 4)))
)
CONFIDENCE_THRESHOLD = float(
    _os.environ.get(
        'SDAR_CONFIDENCE_THRESHOLD',
        str(_config_default(MODEL_CONFIG, 'gap_rollout_confidence_threshold', 0.95)),
    )
)
REMASK_THRESHOLD = float(
    _os.environ.get(
        'SDAR_REMASK_THRESHOLD',
        str(_config_default(MODEL_CONFIG, 'gap_remask_threshold', 0.5)),
    )
)
REMASK_START_RATIO = float(_os.environ.get('SDAR_REMASK_START_RATIO', '0.0'))
REMASK_INTERVAL_BLOCKS = int(_os.environ.get('SDAR_REMASK_INTERVAL_BLOCKS', '1'))
REMASK_WINDOW_BLOCKS = int(
    _os.environ.get(
        'SDAR_REMASK_WINDOW_BLOCKS',
        str(_config_default(MODEL_CONFIG, 'gap_remask_window_blocks', 5)),
    )
)
REMASK_START_TOKENS = int(_os.environ.get('SDAR_REMASK_START_TOKENS', '192'))
REMASK_PREFIX_GUARD_TOKENS = int(
    _os.environ.get('SDAR_REMASK_PREFIX_GUARD_TOKENS', str(REMASK_START_TOKENS))
)
REMASK_TAIL_GUARD_BLOCKS = int(_os.environ.get('SDAR_REMASK_TAIL_GUARD_BLOCKS', '1'))
ROLLOUT_STRATEGY = _os.environ.get(
    'SDAR_ROLLOUT_STRATEGY',
    str(_config_default(MODEL_CONFIG, 'gap_rollout_strategy', 'low_confidence_dynamic')),
)
MAX_NEW_TOKENS = int(_os.environ.get('SDAR_MAX_NEW_TOKENS', '64'))
TOP_P = float(_os.environ.get('SDAR_TOP_P', '1.0'))
TOP_K = int(_os.environ.get('SDAR_TOP_K', '1'))
TEMPERATURE = float(_os.environ.get('SDAR_TEMPERATURE', '0.0'))
TORCH_DTYPE = _os.environ.get('SDAR_TORCH_DTYPE', 'bfloat16')
TEST_RANGE = _os.environ.get('SDAR_TEST_RANGE')

if INFER_BATCH_SIZE < 1:
    raise ValueError('SDAR_INFER_BATCH_SIZE must be a positive integer.')

torch_dtype = {
    'float16': 'torch.float16',
    'bfloat16': 'torch.bfloat16',
    'float32': 'torch.float',
}.get(TORCH_DTYPE)
if torch_dtype is None:
    raise ValueError("SDAR_TORCH_DTYPE must be one of: float16, bfloat16, float32.")

mmlu_all_sets = [
    'college_biology',
    'college_chemistry',
    'college_computer_science',
    'college_mathematics',
    'college_physics',
    'electrical_engineering',
    'astronomy',
    'anatomy',
    'abstract_algebra',
    'machine_learning',
    'clinical_knowledge',
    'global_facts',
    'management',
    'nutrition',
    'marketing',
    'professional_accounting',
    'high_school_geography',
    'international_law',
    'moral_scenarios',
    'computer_security',
    'high_school_microeconomics',
    'professional_law',
    'medical_genetics',
    'professional_psychology',
    'jurisprudence',
    'world_religions',
    'philosophy',
    'virology',
    'high_school_chemistry',
    'public_relations',
    'high_school_macroeconomics',
    'human_sexuality',
    'elementary_mathematics',
    'high_school_physics',
    'high_school_computer_science',
    'high_school_european_history',
    'business_ethics',
    'moral_disputes',
    'high_school_statistics',
    'miscellaneous',
    'formal_logic',
    'high_school_government_and_politics',
    'prehistory',
    'security_studies',
    'high_school_biology',
    'logical_fallacies',
    'high_school_world_history',
    'professional_medicine',
    'high_school_mathematics',
    'college_medicine',
    'high_school_us_history',
    'sociology',
    'econometrics',
    'high_school_psychology',
    'human_aging',
    'us_foreign_policy',
    'conceptual_physics',
]

mmlu_reader_cfg = dict(
    input_columns=['input', 'A', 'B', 'C', 'D'],
    output_column='target',
    train_split='dev',
)

datasets = []
for name in mmlu_all_sets:
    hint = (
        f'There is a single choice question about {name.replace("_", " ")}. '
        'Answer the question by replying A, B, C or D.'
    )
    datasets.append(
        dict(
            abbr=f'lukaemon_mmlu_{name}',
            type=MMLUDataset,
            path='opencompass/mmlu',
            name=name,
            reader_cfg=mmlu_reader_cfg,
            infer_cfg=dict(
                ice_template=dict(
                    type=PromptTemplate,
                    template=dict(
                        round=[
                            dict(
                                role='HUMAN',
                                prompt=(
                                    f'{hint}\nQuestion: {{input}}\nA. {{A}}\nB. {{B}}\n'
                                    'C. {C}\nD. {D}\nAnswer: '
                                ),
                            ),
                            dict(role='BOT', prompt='{target}\n'),
                        ]
                    ),
                ),
                prompt_template=dict(
                    type=PromptTemplate,
                    template=dict(
                        begin='</E>',
                        round=[
                            dict(
                                role='HUMAN',
                                prompt=(
                                    f'{hint}\nQuestion: {{input}}\nA. {{A}}\nB. {{B}}\n'
                                    'C. {C}\nD. {D}\nAnswer: '
                                ),
                            ),
                        ],
                    ),
                    ice_token='</E>',
                ),
                retriever=dict(type=FixKRetriever, fix_id_list=[0, 1, 2, 3, 4]),
                inferencer=dict(type=GenInferencer),
            ),
            eval_cfg=dict(
                evaluator=dict(type=AccwithDetailsEvaluator),
                pred_postprocessor=dict(type=first_option_postprocess, options='ABCD'),
            ),
        )
    )

for dataset in datasets:
    dataset['infer_cfg']['inferencer']['max_out_len'] = MAX_NEW_TOKENS
    dataset['infer_cfg']['inferencer']['batch_size'] = INFER_BATCH_SIZE
    if TEST_RANGE:
        dataset['reader_cfg']['test_range'] = TEST_RANGE

model_abbr = (
    f'{MODEL_NAME}-gap-mmlu-b{BLOCK_LENGTH}-thr{_format_threshold(CONFIDENCE_THRESHOLD)}'
    f'-rt{_format_threshold(REMASK_THRESHOLD)}'
    f'-t{_format_threshold(TEMPERATURE)}'
    f'-rs{_format_threshold(REMASK_START_RATIO)}'
    f'-ri{REMASK_INTERVAL_BLOCKS}'
    f'-rw{REMASK_WINDOW_BLOCKS}'
    f'-rstk{REMASK_START_TOKENS}'
    f'-pg{REMASK_PREFIX_GUARD_TOKENS}'
    f'-tg{REMASK_TAIL_GUARD_BLOCKS}'
)

models = [
    dict(
        type=SDARGapwithChatTemplate,
        abbr=model_abbr,
        path=MODEL_PATH,
        run_cfg=dict(num_gpus=1),
        generation_kwargs=dict(
            mask_id=151669,
            gen_length=MAX_NEW_TOKENS,
            block_length=BLOCK_LENGTH,
            denoising_steps=BLOCK_LENGTH,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            top_p=TOP_P,
            remasking_strategy=ROLLOUT_STRATEGY,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            remask_threshold=REMASK_THRESHOLD,
            remask_start_ratio=REMASK_START_RATIO,
            remask_interval_blocks=REMASK_INTERVAL_BLOCKS,
            remask_window_blocks=REMASK_WINDOW_BLOCKS,
            remask_start_tokens=REMASK_START_TOKENS,
            remask_prefix_guard_tokens=REMASK_PREFIX_GUARD_TOKENS,
            remask_tail_guard_blocks=REMASK_TAIL_GUARD_BLOCKS,
        ),
        model_kwargs=dict(
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            device_map='cuda',
        ),
    )
]

mmlu_summary_groups = []
_mmlu_humanities = ['formal_logic', 'high_school_european_history', 'high_school_us_history', 'high_school_world_history', 'international_law', 'jurisprudence', 'logical_fallacies', 'moral_disputes', 'moral_scenarios', 'philosophy', 'prehistory', 'professional_law', 'world_religions']
_mmlu_humanities = ['lukaemon_mmlu_' + s for s in _mmlu_humanities]
mmlu_summary_groups.append({'name': 'mmlu-humanities', 'subsets': _mmlu_humanities})

_mmlu_stem = ['abstract_algebra', 'anatomy', 'astronomy', 'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics', 'college_physics', 'computer_security', 'conceptual_physics', 'electrical_engineering', 'elementary_mathematics', 'high_school_biology', 'high_school_chemistry', 'high_school_computer_science', 'high_school_mathematics', 'high_school_physics', 'high_school_statistics', 'machine_learning']
_mmlu_stem = ['lukaemon_mmlu_' + s for s in _mmlu_stem]
mmlu_summary_groups.append({'name': 'mmlu-stem', 'subsets': _mmlu_stem})

_mmlu_social_science = ['econometrics', 'high_school_geography', 'high_school_government_and_politics', 'high_school_macroeconomics', 'high_school_microeconomics', 'high_school_psychology', 'human_sexuality', 'professional_psychology', 'public_relations', 'security_studies', 'sociology', 'us_foreign_policy']
_mmlu_social_science = ['lukaemon_mmlu_' + s for s in _mmlu_social_science]
mmlu_summary_groups.append({'name': 'mmlu-social-science', 'subsets': _mmlu_social_science})

_mmlu_other = ['business_ethics', 'clinical_knowledge', 'college_medicine', 'global_facts', 'human_aging', 'management', 'marketing', 'medical_genetics', 'miscellaneous', 'nutrition', 'professional_accounting', 'professional_medicine', 'virology']
_mmlu_other = ['lukaemon_mmlu_' + s for s in _mmlu_other]
mmlu_summary_groups.append({'name': 'mmlu-other', 'subsets': _mmlu_other})

_mmlu_all = _mmlu_humanities + _mmlu_stem + _mmlu_social_science + _mmlu_other
_mmlu_weights = {'college_biology': 144, 'college_chemistry': 100, 'college_computer_science': 100, 'college_mathematics': 100, 'college_physics': 102, 'electrical_engineering': 145, 'astronomy': 152, 'anatomy': 135, 'abstract_algebra': 100, 'machine_learning': 112, 'clinical_knowledge': 265, 'global_facts': 100, 'management': 103, 'nutrition': 306, 'marketing': 234, 'professional_accounting': 282, 'high_school_geography': 198, 'international_law': 121, 'moral_scenarios': 895, 'computer_security': 100, 'high_school_microeconomics': 238, 'professional_law': 1534, 'medical_genetics': 100, 'professional_psychology': 612, 'jurisprudence': 108, 'world_religions': 171, 'philosophy': 311, 'virology': 166, 'high_school_chemistry': 203, 'public_relations': 110, 'high_school_macroeconomics': 390, 'human_sexuality': 131, 'elementary_mathematics': 378, 'high_school_physics': 151, 'high_school_computer_science': 100, 'high_school_european_history': 165, 'business_ethics': 100, 'moral_disputes': 346, 'high_school_statistics': 216, 'miscellaneous': 783, 'formal_logic': 126, 'high_school_government_and_politics': 193, 'prehistory': 324, 'security_studies': 245, 'high_school_biology': 310, 'logical_fallacies': 163, 'high_school_world_history': 237, 'professional_medicine': 272, 'high_school_mathematics': 270, 'college_medicine': 173, 'high_school_us_history': 204, 'sociology': 201, 'econometrics': 114, 'high_school_psychology': 545, 'human_aging': 223, 'us_foreign_policy': 100, 'conceptual_physics': 235}
_mmlu_weights = {'lukaemon_mmlu_' + k: v for k, v in _mmlu_weights.items()}
mmlu_summary_groups.append({'name': 'mmlu', 'subsets': _mmlu_all})
mmlu_summary_groups.append({'name': 'mmlu-weighted', 'subsets': _mmlu_all, 'weights': _mmlu_weights})

summarizer = dict(
    dataset_abbrs=[
        ['mmlu', 'naive_average'],
        ['mmlu-weighted', 'weighted_average'],
        'mmlu',
        'mmlu-stem',
        'mmlu-social-science',
        'mmlu-humanities',
        'mmlu-other',
    ],
    summary_groups=mmlu_summary_groups,
)

infer = dict(
    partitioner=dict(type=NumWorkerPartitioner, num_worker=NUM_WORKERS),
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

work_dir = _os.environ.get('SDAR_WORK_DIR', './outputs/eval-sdar-gap-mmlu')

globals().pop('_default_num_workers', None)
globals().pop('_format_threshold', None)
globals().pop('_has_model_weights', None)
globals().pop('_load_model_config', None)
globals().pop('_config_default', None)
globals().pop('_os', None)
globals().pop('_pathlib', None)
globals().pop('_json', None)
