from mmengine.config import read_base

with read_base():
    from .eval_sdar_lmdeploy import *  # noqa: F401,F403

from opencompass.models import LMDeployGapRegeneratewithChatTemplate

_os_gap = __import__("os")


def _gap_env_int(name: str, default: int) -> int:
    value = _os_gap.environ.get(name)
    if value is None:
        return default
    return int(value.strip())


def _gap_env_float(name: str, default: float) -> float:
    value = _os_gap.environ.get(name)
    if value is None:
        return default
    return float(value.strip())


def _gap_format_threshold(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "_")


GAP_REMASK_THRESHOLD = _gap_env_float("SDAR_REMASK_THRESHOLD", 0.5)
GAP_REMASK_INTERVAL_BLOCKS = _gap_env_int("SDAR_REMASK_INTERVAL_BLOCKS", 1)
GAP_REMASK_START_TOKENS = _gap_env_int("SDAR_REMASK_START_TOKENS", 192)
GAP_REMASK_START_BLOCK = max(
    1, (GAP_REMASK_START_TOKENS + BLOCK_LENGTH - 1) // BLOCK_LENGTH
)
GAP_REMASK_PREFIX_GUARD_TOKENS = _gap_env_int(
    "SDAR_REMASK_PREFIX_GUARD_TOKENS",
    GAP_REMASK_START_TOKENS,
)
GAP_REMASK_TAIL_GUARD_BLOCKS = _gap_env_int(
    "SDAR_REMASK_TAIL_GUARD_BLOCKS",
    1,
)
GAP_REGENERATE_WINDOW_BLOCKS = _gap_env_int("SDAR_GAP_REGENERATE_WINDOW_BLOCKS", 3)
GAP_REGENERATE_CHECK_INTERVAL_BLOCKS = _gap_env_int(
    "SDAR_GAP_REGENERATE_CHECK_INTERVAL_BLOCKS",
    2,
)
GAP_REGENERATE_MAX_TOTAL_ROLLBACKS = _gap_env_int(
    "SDAR_GAP_REGENERATE_MAX_TOTAL_ROLLBACKS",
    32,
)
GAP_REGENERATE_MAX_TOTAL_TOKENS = _gap_env_int(
    "SDAR_GAP_REGENERATE_MAX_TOTAL_TOKENS",
    GAP_REGENERATE_MAX_TOTAL_ROLLBACKS
    * GAP_REGENERATE_WINDOW_BLOCKS
    * BLOCK_LENGTH,
)
GAP_REGENERATE_SAMPLING_TOP_K = _gap_env_int(
    "SDAR_GAP_REGENERATE_SAMPLING_TOP_K",
    8,
)
GAP_REGENERATE_SAMPLING_TOP_P = _gap_env_float(
    "SDAR_GAP_REGENERATE_SAMPLING_TOP_P",
    0.95,
)
GAP_REGENERATE_SAMPLING_TEMPERATURE = _gap_env_float(
    "SDAR_GAP_REGENERATE_SAMPLING_TEMPERATURE",
    0.8,
)
GAP_REGENERATE_SEED = _gap_env_int(
    "SDAR_GAP_REGENERATE_SEED",
    20260615,
)
GAP_REMASK_MAX_TOKENS_PER_BLOCK = _gap_env_int(
    "SDAR_GAP_REMASK_MAX_TOKENS_PER_BLOCK",
    _gap_env_int("SDAR_MAX_REMASK_CANDIDATES", 1),
)

model_abbr = (
    f"{MODEL_NAME}-lmdeploy-gapreg-b{BLOCK_LENGTH}"
    f"-thr{_gap_format_threshold(GAP_REMASK_THRESHOLD)}"
    f"-start{GAP_REMASK_START_TOKENS}"
)

models = [
    dict(
        type=LMDeployGapRegeneratewithChatTemplate,
        abbr=model_abbr,
        path=MODEL_PATH,
        run_cfg=dict(num_gpus=1),
        generation_kwargs=generation_kwargs,
        model_kwargs=dict(
            tp=TP,
            dtype="float16",
            dllm_block_length=BLOCK_LENGTH,
            dllm_denoising_steps=BLOCK_LENGTH,
            dllm_confidence_threshold=CONFIDENCE_THRESHOLD,
            dllm_unmasking_strategy=dllm_unmasking_strategy,
            gap_remask_threshold=GAP_REMASK_THRESHOLD,
            gap_remask_interval_blocks=GAP_REMASK_INTERVAL_BLOCKS,
            gap_remask_start_block=GAP_REMASK_START_BLOCK,
            gap_remask_prefix_guard_tokens=GAP_REMASK_PREFIX_GUARD_TOKENS,
            gap_remask_tail_guard_blocks=GAP_REMASK_TAIL_GUARD_BLOCKS,
            gap_remask_max_tokens_per_block=GAP_REMASK_MAX_TOKENS_PER_BLOCK,
            gap_regenerate_window_blocks=GAP_REGENERATE_WINDOW_BLOCKS,
            gap_regenerate_check_interval_blocks=GAP_REGENERATE_CHECK_INTERVAL_BLOCKS,
            gap_regenerate_max_total_rollbacks=GAP_REGENERATE_MAX_TOTAL_ROLLBACKS,
            gap_regenerate_max_total_tokens=GAP_REGENERATE_MAX_TOTAL_TOKENS,
            gap_regenerate_sampling_top_k=GAP_REGENERATE_SAMPLING_TOP_K,
            gap_regenerate_sampling_top_p=GAP_REGENERATE_SAMPLING_TOP_P,
            gap_regenerate_sampling_temperature=GAP_REGENERATE_SAMPLING_TEMPERATURE,
            gap_regenerate_seed=GAP_REGENERATE_SEED,
        ),
    )
]

del _gap_env_float
del _gap_env_int
del _gap_format_threshold
del _os_gap
