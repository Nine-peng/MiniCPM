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


QUALITY_PROTOCOL = "ceval_final_line_v2"
QUALITY_INSTRUCTION = (
    "\n\n请用最后一行提交答案，格式为“最终答案：X”，X 只能是 A、B、C 或 D。"
    "建议直接提交答案；若需要推理，请保持简短，并在最后一行之前完成。"
)
FINAL_LINE = re.compile(r"最终答案\s*[:：]\s*([ABCD])", re.IGNORECASE)


def parse_quality_answer(text, protocol=None):
    if protocol != QUALITY_PROTOCOL:
        return parse_ceval_answer(text)
    if not isinstance(text, str) or not text.strip():
        return None
    match = FINAL_LINE.fullmatch(text.strip().splitlines()[-1].strip())
    return match.group(1).upper() if match else None
