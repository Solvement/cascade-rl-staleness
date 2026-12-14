"""Scalar rewards for plain-text completions and E0 JSONL targets."""

import json
import os
import re
from functools import lru_cache

from langdetect import LangDetectException
from math_verify import LatexExtractionConfig, parse, verify

from .if_adapter import check_constraint

_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_BRACE = re.compile(r"\\[{}]|[{}]")
_EXTRACTION = (LatexExtractionConfig(try_extract_without_anchor=False, boxed_match_priority=0),)
_MAX_MATH_CHARS = 512
# Math-Verify 0.9.0's Windows timeout uses an unpicklable local process target.
# Burst uses the native five-second signal timeout.
_MATH_TIMEOUT = 5 if os.name == "posix" else None


def _answer_text(text):
    return text.rsplit("</think>", 1)[-1].strip()


def score_if(text: str, target: str) -> float:
    """Return 1.0 when the response satisfies its recorded IF constraint."""
    answer = _answer_text(text)
    if not answer:
        return 0.0
    try:
        return float(bool(check_constraint(answer, json.loads(target))))
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, LangDetectException):
        return 0.0


def last_boxed(text: str) -> str | None:
    """Extract the contents of the final LaTeX box, including nested groups."""
    box = None
    for box in _BOX.finditer(text):
        pass
    if box is None:
        return None
    start = box.end()
    depth = 1
    for token in _BRACE.finditer(text, start):
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0:
                return text[start:token.start()].strip() or None
    return None


@lru_cache(maxsize=4096)
def _parse_gold(target):
    return _parse_math(target)


def _parse_math(value):
    if not value or len(value) > _MAX_MATH_CHARS:
        return []
    return parse(
        rf"\boxed{{{value}}}",
        extraction_config=_EXTRACTION,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=_MATH_TIMEOUT,
    )


def supports_math_target(target: str) -> bool:
    """Whether the math parser can grade this gold answer."""
    return bool(_parse_gold(target))


def score_math(text: str, target: str) -> float:
    """Compare the last boxed final answer symbolically to the unboxed gold."""
    prediction = last_boxed(_answer_text(text))
    if not prediction or not target:
        return 0.0
    gold = _parse_gold(target)
    parsed = _parse_math(prediction)
    return float(bool(gold and parsed and verify(gold, parsed, timeout_seconds=_MATH_TIMEOUT)))
