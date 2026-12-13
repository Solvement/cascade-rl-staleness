"""Map the published RLVR-IFeval labels to the IFEvalG checker interface."""

import json
import operator
import re

from .ifevalg.instructions import _detect_language
from .ifevalg.instructions_registry import INSTRUCTION_DICT

# IFEvalG checker IDs and their argument names, keyed by RLVR-IFeval label.
_CHECKERS = {
    "validate_forbidden_words": ("keywords:forbidden_words", {"forbidden_words": "forbidden_words"}),
    "validate_highlighted_sections": ("detectable_format:number_highlighted_sections", {"num_highlights": "N"}),
    "validate_no_commas": ("punctuation:no_comma", {}),
    "validate_paragraphs": (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": "N", "nth_paragraph": "i", "first_word": "first_word"},
    ),
    "validate_placeholders": ("detectable_content:number_placeholders", {"num_placeholders": "N"}),
    "validate_quotation": ("startend:quotation", {}),
    "validate_title": ("detectable_format:title", {}),
    "validate_two_responses": ("combination:two_responses", {}),
    "verify_bullet_points": ("detectable_format:number_bullet_lists", {"num_bullets": "N"}),
    "verify_keywords": ("keywords:existence", {"keywords": "keyword_list"}),
}

_OPTIONS = {
    "yes/no/maybe": ("yes", "no", "maybe"),
    "I know or I don't know": ("i know", "i don't know"),
    "a), b), c), d)": ("a)", "b)", "c)", "d)"),
}

_COUNTS = {
    "validate_frequency_capital_words": lambda text: len(re.findall(r"\b[A-Z]+\b", text)),
    "validate_word_constraint": lambda text: len(text.split()),
    "verify_sentence_constraint": lambda text: len(
        re.split(r"(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=[.!?。！？])\s+", text)
    ),
}

_COMPARATORS = {"at least": operator.ge, "at most": operator.le}


def normalize_label(label, constraint):
    """Remove nulls and correct the recorded prefix for repeat-prompt rows."""
    label = {key: value for key, value in label.items() if value is not None}
    if label["func_name"] == "validate_repeat_prompt":
        prompt = label["original_prompt"]
        if not constraint or prompt.count(constraint) != 1:
            raise ValueError("Could not locate the repeat instruction in its source prompt")
        label["original_prompt"] = prompt.replace(constraint, "", 1).strip()
    return label


def check_constraint(value, label):
    name = label["func_name"]
    if name in _CHECKERS:
        instruction, arg_map = _CHECKERS[name]
        checker = INSTRUCTION_DICT[instruction](instruction)
        args = {arg: label[key] for arg, key in arg_map.items()}
        if name == "verify_keywords":
            args["keywords"] = [re.escape(keyword) for keyword in args["keywords"]]
        if name == "validate_two_responses" and value.count("******") != 1:
            return False
        checker.build_description(**args)
        return checker.check_following(value)

    # These labels express constraints that differ from the IFEvalG checker
    # definitions (such as exact counts or RLVR-specific separators).
    if name in _COUNTS:
        actual = _COUNTS[name](value)
        expected = label["N"]
        relation = label["quantifier"]
        if relation == "around":
            tolerance = 1 if name == "verify_sentence_constraint" else max(round(expected * 0.1), 1)
            return abs(actual - expected) <= tolerance
        return _COMPARATORS[relation](actual, expected)
    if name == "validate_choice":
        return value.casefold().rstrip(".!?") in _OPTIONS[label["options"]]
    if name == "validate_end":
        return value.endswith(label["end_phrase"])
    if name == "validate_json_format":
        def reject_constant(constant):
            raise ValueError(f"Invalid JSON constant: {constant}")

        json.loads(value, parse_constant=reject_constant)
        return True
    if name in {"validate_lowercase", "validate_uppercase"}:
        correct_case = value.islower() if name == "validate_lowercase" else value.isupper()
        return correct_case and _detect_language(value.lower()) == "en"
    if name == "validate_repeat_prompt":
        prefix = label["original_prompt"]
        return bool(prefix and value.startswith(prefix) and value[len(prefix):].strip())
    if name == "validate_sections":
        marker = re.escape(label["section_splitter"])
        headings = re.findall(rf"^[ \t]*{marker}[ \t]*(\d+)\b", value, re.MULTILINE)
        return headings == [str(i) for i in range(1, label["N"] + 1)]
    if name == "verify_keyword_frequency":
        word = re.escape(label["word"])
        return len(re.findall(rf"\b{word}\b", value, re.IGNORECASE)) == label["N"]
    if name == "verify_letter_frequency":
        return value.count(label["letter"]) == label["N"]
    if name == "verify_paragraph_count":
        paragraphs = value.split("* * *")
        return len(paragraphs) == label["N"] and all(p.strip() for p in paragraphs)
    if name == "verify_postscript":
        marker = re.escape(label["postscript_marker"])
        return bool(re.search(rf"(?:^|\n)[ \t]*{marker}[ \t]*\S[^\n]*$", value, re.IGNORECASE))
    raise KeyError(name)
