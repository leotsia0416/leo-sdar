from mmengine.config import read_base

with read_base():
    from .eval_sdar_lmdeploy import *  # noqa: F401,F403

from opencompass.models import LMDeployGapRemaskwithChatTemplate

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
GAP_REMASK_START_TOKENS = _gap_env_int("SDAR_REMASK_START_TOKENS", 192)
GAP_REMASK_START_BLOCK = max(
    1, (GAP_REMASK_START_TOKENS + BLOCK_LENGTH - 1) // BLOCK_LENGTH
)
MAX_REMASK_CANDIDATES = _gap_env_int("SDAR_MAX_REMASK_CANDIDATES", 1)

model_abbr = (
    f"{MODEL_NAME}-lmdeploy-gapremask-b{BLOCK_LENGTH}"
    f"-thr{_gap_format_threshold(GAP_REMASK_THRESHOLD)}"
    f"-start{GAP_REMASK_START_TOKENS}"
    f"-cand{MAX_REMASK_CANDIDATES}"
)

models = [
    dict(
        type=LMDeployGapRemaskwithChatTemplate,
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
            gap_remask_start_block=GAP_REMASK_START_BLOCK,
            max_remask_candidates=MAX_REMASK_CANDIDATES,
        ),
    )
]

del _gap_env_float
del _gap_env_int
del _gap_format_threshold
del _os_gap
