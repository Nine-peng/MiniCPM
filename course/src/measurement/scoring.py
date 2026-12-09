"""Strict option parsing and accuracy scoring for C-Eval."""

import re
import unicodedata

OPTIONS = {"A", "B", "C", "D"}

# Only accept a bare option or an explicit answer label.
ANSWER_PATTERNS = (
    re.compile(r"^\s*([ABCD])\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:答案|最终答案)\s*[:：]\s*([ABCD])\s*$", re.IGNORECASE),
)


def parse_ceval_answer(text):
    """Return A/B/C/D for an unambiguous answer; otherwise return None."""
    if not isinstance(text, str) or not text.strip():
        return None

    text = unicodedata.normalize("NFKC", text)
    for pattern in ANSWER_PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            return match.group(1).upper()

    return None


def score_ceval_option(prediction, reference_answer):
    """Invalid predictions score zero and remain in the denominator."""
    reference = (
        reference_answer.upper()
        if isinstance(reference_answer, str)
        else None
    )

    if reference not in OPTIONS:
        raise ValueError("reference_answer must be A, B, C, or D")

    predicted = parse_ceval_answer(prediction)
    return int(predicted is not None and predicted == reference)
