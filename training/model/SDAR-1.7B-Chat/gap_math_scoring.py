"""Legacy DRPO rollout math scoring, detached from OpenCompass.

The functions in this module preserve the postprocessing and equivalence rules
that the training model previously imported dynamically from
``opencompass.datasets.math``.
"""

from __future__ import annotations

import re


def last_boxed_only_string(string: str) -> str | None:
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    right_brace_idx = None
    num_left_braces_open = 0
    for i in range(idx, len(string)):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(value: str) -> str | None:
    left = "\\boxed{"
    try:
        assert value[: len(left)] == left
        assert value[-1] == "}"
        return value[len(left) : -1]
    except Exception:
        return None


def extract_boxed_answer(prediction: str, strip_double_curly_brace: bool = False) -> str | None:
    boxed = last_boxed_only_string(prediction)
    if boxed is None:
        return None
    answer = remove_boxed(boxed)
    if answer is None:
        return None
    if strip_double_curly_brace:
        match = re.match(r"^\{(.*)\}$", answer)
        if match:
            answer = match.group(1)
    return answer


def normalize_final_answer(final_answer: str) -> str:
    substitutions = [
        ("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""),
        (r"\ ", ""), (" ", ""), ("mbox", "text"),
        (",\\text{and}", ","), ("\\text{and}", ","),
        ("\\text{m}", "\\text{}"), ("\\le", "<"),
    ]
    removed_expressions = [
        "square", "ways", "integers", "dollars", "mph", "inches", "ft",
        "hours", "km", "units", "\\ldots", "sue", "points", "feet", "minutes",
        "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals",
        "edges", "students", "childrentickets", "multiples", "\\text{s}",
        "\\text{.}", "\\text{\ns}", "\\text{}^2", "\\text{}^3", "\\text{\n}",
        "\\text{}", r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!",
        "{,}", '"', "\\dots", "\n", "\r", "\f",
    ]
    for before, after in substitutions:
        final_answer = final_answer.replace(before, after)
    for expression in removed_expressions:
        final_answer = final_answer.replace(expression, "")

    final_answer = re.sub(r"(\\text\{)\((.*?)\)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", r"\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", r"\2", final_answer)
    assert "\n" not in final_answer
    assert "\r" not in final_answer
    assert "\f" not in final_answer
    matches = re.findall(r"finalansweris(.*)", final_answer)
    if matches:
        final_answer = matches[-1]
    matches = re.findall(r"answer?is:?(.*)", final_answer)
    if matches:
        final_answer = matches[-1]
    matches = re.findall(r"oxed\{(.*?)\}", final_answer)
    if matches:
        final_answer = matches[-1]
    matches = re.findall(r"\$(.*?)\$", final_answer)
    if matches:
        final_answer = matches[-1]
    final_answer = final_answer.strip()
    if "rac" in final_answer and "\\frac" not in final_answer:
        final_answer = final_answer.replace("rac", "\\frac")
    final_answer = re.sub(r"(frac)([^{])(.)", r"frac{\2}{\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", r"sqrt{\2}", final_answer)
    final_answer = final_answer.replace("$", "")
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    return final_answer


def math_postprocess_v2(text: str) -> str:
    candidate = extract_boxed_answer(text, strip_double_curly_brace=True)
    if candidate:
        return candidate
    for maybe_answer in text.split("."):
        if re.search("final answer|answer is", maybe_answer.lower()):
            return normalize_final_answer(maybe_answer)
    return normalize_final_answer(text.split(".")[0])


def _extract_last_number(text: str) -> str | None:
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def math_postprocess_sdar(text: str) -> str:
    candidate = extract_boxed_answer(text, strip_double_curly_brace=True)
    if candidate:
        last_number = _extract_last_number(candidate)
        if last_number is not None:
            return last_number
        return normalize_final_answer(candidate)
    for maybe_answer in text.split("."):
        if re.search("final answer|answer is", maybe_answer.lower()):
            last_number = _extract_last_number(maybe_answer)
            if last_number is not None:
                return last_number
            return normalize_final_answer(maybe_answer)
    if "</think>" in text:
        last_number = _extract_last_number(text.rsplit("</think>", 1)[-1])
        if last_number is not None:
            return last_number
    last_number = _extract_last_number(text[-256:])
    if last_number is not None:
        return last_number
    return math_postprocess_v2(text)


class LegacyMATHEvaluator:
    """Exact v1/v2 equivalence implementation used by rollout rewards."""

    def __init__(self, version: str = "v1"):
        if version not in {"v1", "v2"}:
            raise ValueError(f"Unsupported MATH evaluator version: {version}")
        self.version = version

    @staticmethod
    def _fix_fracs(string: str) -> str:
        substrings = string.split("\\frac")
        new_string = substrings[0]
        for substring in substrings[1:]:
            new_string += "\\frac"
            if substring and substring[0] == "{":
                new_string += substring
                continue
            if len(substring) < 2:
                return string
            a, b = substring[0], substring[1]
            remainder = substring[2:]
            if b != "{":
                new_string += "{" + a + "}{" + b + "}" + remainder
            else:
                new_string += "{" + a + "}" + b + remainder
        return new_string

    @staticmethod
    def _fix_a_slash_b(string: str) -> str:
        if len(string.split("/")) != 2:
            return string
        a, b = string.split("/")
        try:
            a_int, b_int = int(a), int(b)
            assert string == f"{a_int}/{b_int}"
            return "\\frac{" + str(a_int) + "}{" + str(b_int) + "}"
        except (AssertionError, ValueError):
            return string

    @staticmethod
    def _remove_right_units(string: str) -> str:
        if "\\text{ " not in string:
            return string
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]

    @staticmethod
    def _fix_sqrt(string: str) -> str:
        if "\\sqrt" not in string:
            return string
        splits = string.split("\\sqrt")
        new_string = splits[0]
        for split in splits[1:]:
            if split[0] != "{":
                new_string += "\\sqrt{" + split[0] + "}" + split[1:]
            else:
                new_string += "\\sqrt" + split
        return new_string

    @staticmethod
    def _fix_sqrt_v2(string: str) -> str:
        return re.sub(r"\\sqrt(\w+)", r"\\sqrt{\1}", string)

    def _strip_string(self, string: str) -> str:
        string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
        string = string.replace("tfrac", "frac").replace("dfrac", "frac")
        string = string.replace("\\left", "").replace("\\right", "")
        string = string.replace("^{\\circ}", "").replace("^\\circ", "")
        string = string.replace("\\$", "")
        string = self._remove_right_units(string)
        string = string.replace("\\%", "").replace("\%", "")
        string = string.replace(" .", " 0.").replace("{.", "{0.")
        if not string:
            return string
        if string[0] == ".":
            string = "0" + string
        if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
        string = self._fix_sqrt(string).replace(" ", "")
        string = self._fix_fracs(string)
        if string == "0.5":
            string = "\\frac{1}{2}"
        return self._fix_a_slash_b(string)

    def _strip_string_v2(self, string: str) -> str:
        string = str(string).strip().replace("\n", "").rstrip(".")
        string = string.replace("\\!", "").replace("\\ ", "")
        string = string.replace("\\\\", "\\").replace("\\\\", "\\")
        string = string.replace("tfrac", "frac").replace("dfrac", "frac")
        string = string.replace("\\left", "").replace("\\right", "")
        without_unit = re.sub(r"\\text{.*?}$", "", string).strip()
        if without_unit and without_unit != string:
            string = without_unit
        string = string.replace("^{\\circ}", "").replace("^\\circ", "")
        string = string.replace("\\$", "").replace("$", "")
        string = string.replace("\\text", "").replace("x\\in", "")
        string = string.replace("\\%", "").replace("\%", "").replace("%", "")
        string = string.replace(" .", " 0.").replace("{.", "{0.")
        string = string.replace("\\cdot", "")
        string = string.replace("infinity", "\\infty")
        if "\\infty" not in string:
            string = string.replace("inf", "\\infty")
        string = string.replace("+\\inity", "\\infty")
        string = string.replace("and", "").replace("\\mathbf", "")
        string = re.sub(r"\\mbox{.*?}", "", string)
        string.replace("'", "")
        string.replace('"', "")
        if "j" in string and "i" not in string:
            string = string.replace("j", "i")
        string = re.sub(r"(\d+)\.0+([^\d])", r"\1\2", string)
        string = re.sub(r"(\d+)\.0+$", r"\1", string)
        if not string:
            return string
        if string[0] == ".":
            string = "0" + string
        if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
            string = string.split("=")[1]
        string = self._fix_sqrt_v2(string).replace(" ", "")
        string = self._fix_fracs(string)
        return self._fix_a_slash_b(string)

    def is_equiv(self, first: str | None, second: str | None, verbose: bool = False) -> bool:
        if first is None and second is None:
            return True
        if first is None or second is None:
            return False
        strip = self._strip_string if self.version == "v1" else self._strip_string_v2
        try:
            first_stripped, second_stripped = strip(first), strip(second)
            if verbose:
                print(first_stripped, second_stripped)
            if first_stripped == second_stripped:
                return True
            if normalize_final_answer(first_stripped) == normalize_final_answer(second_stripped):
                return True
        except Exception:
            pass
        try:
            if normalize_final_answer(first) == normalize_final_answer(second):
                return True
        except Exception:
            pass
        return first == second
