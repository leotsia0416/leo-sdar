"""Dataset scoring rules used by the canonical evaluator.

MATH-500 intentionally keeps the exact extraction behavior used for the
reported 64.4% result.  In particular, an incomplete ``\\boxed{`` answer must
not fall back to a number mentioned earlier in the reasoning.
"""

from __future__ import annotations

import re


def _fallback_normalize(value: str) -> str:
    value = value.strip().replace(",", "")
    value = re.sub(r"\s+", "", value)
    return value.rstrip(".")


def score_prediction(
    dataset: str,
    prediction: str,
    answer: str,
) -> tuple[bool, str, str]:
    """Score one prediction with the dataset's pinned extraction rule."""
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        gold = parse(
            f"${answer}$",
            extraction_mode="first_match",
            extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()],
        )
        prediction_extractors = [
            LatexExtractionConfig(
                normalization_config=NormalizationConfig(
                    nits=False,
                    malformed_operators=False,
                    basic_latex=True,
                    equations=True,
                    boxed="all",
                    units=True,
                ),
                boxed_match_priority=0,
                try_extract_without_anchor=False,
            )
        ]
        # This extra fallback was used by the newer GSM8K evaluator, but not
        # by the OpenCompass MATH evaluator that produced 322/500.
        if dataset != "math500":
            prediction_extractors.append(ExprExtractionConfig())
        parsed = parse(
            prediction,
            extraction_mode="first_match",
            extraction_config=prediction_extractors,
        )
        if gold:
            return bool(verify(parsed, gold)), str(parsed), str(gold)
    except Exception:
        pass

    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", prediction.replace(",", ""))
    parsed_text = numbers[-1] if numbers else prediction
    return (
        _fallback_normalize(parsed_text) == _fallback_normalize(answer),
        parsed_text,
        answer,
    )
