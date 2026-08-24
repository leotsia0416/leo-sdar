"""Model exports used by the repository's Hugging Face evaluator.

The upstream registry imported every optional API, VLLM, and LMDeploy backend
at module import time. This evaluation fork intentionally exposes only the
canonical Hugging Face SDAR implementations.
"""

from .base import BaseModel, LMTemplateParser  # noqa: F401
from .base_api import APITemplateParser, BaseAPIModel  # noqa: F401
from .huggingface_bd3 import BD3withChatTemplate  # noqa: F401
from .huggingface_sdar_gap import SDARGapwithChatTemplate  # noqa: F401
