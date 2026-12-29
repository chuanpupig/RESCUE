"""Shared numerical evaluation for circuit tuning and full LoRA."""

import re
from typing import Any, Dict, NamedTuple, Optional, Sequence

_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def safe_get(item: Dict[str, Any], keys: Sequence[str], default=None):
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return default


def normalize_text(value: Optional[Any]) -> str:
    return "" if value is None else str(value).strip()


def normalize_answer_str(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return text.lower().strip()
    val = matches[-1].replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        number = float(val)
        if abs(number - round(number)) < 1e-9:
            return str(int(round(number)))
        return ("%.10f" % number).rstrip("0").rstrip(".")
    except Exception:
        return val


def strip_think_blocks(text: str) -> str:
    text = str(text or "")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def clean_generation_for_scoring(text: str) -> str:
    text = strip_think_blocks(text)
    for token in [
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ]:
        text = text.replace(token, "")
    cut_position = len(text)
    for marker in [
        "\nQuestion:",
        "\nHuman:",
        "\nComment:",
        "\nInstruction:",
        "\nUser:",
        "\nAssistant:",
        "\n[INST]",
    ]:
        position = text.find(marker)
        if position != -1:
            cut_position = min(cut_position, position)
    return text[:cut_position].strip()


def _last_number(text: str) -> str:
    numbers = _NUMBER_RE.findall(text or "")
    return normalize_answer_str(numbers[-1]) if numbers else ""


def _parse_clean_answer(text: str) -> str:
    """Final Answer -> GSM8K #### -> final generated number."""
    if not text:
        return ""
    patterns = [
        r"Final\s+[Aa]nswer\s*[:：]\s*([^\n\r]+)",
        r"####\s*([^\n\r]+)",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if matches:
            answer_line = matches[-1].group(1).strip()
            if "=" in answer_line:
                rhs_number = _last_number(answer_line.split("=")[-1])
                if rhs_number:
                    return rhs_number
            answer_number = _last_number(answer_line)
            return answer_number if answer_number else answer_line
    return _last_number(text)


def has_explicit_final_answer(text: str) -> bool:
    text = clean_generation_for_scoring(text)
    return bool(
        re.search(
            r"Final\s+answer\s*[:：]\s*[^\n\r]+|####\s*[^\n\r]+",
            text,
            flags=re.IGNORECASE,
        )
    )


def extract_ground_truth(row: Dict[str, Any]) -> str:
    """Extract the final GSM8K label instead of an intermediate rationale number."""
    explicit = normalize_text(safe_get(row, ["ground_truth", "label"]))
    if explicit:
        marked = re.findall(r"####\s*([^\n\r]+)", explicit)
        return _last_number(marked[-1] if marked else explicit) or explicit

    raw_answer = normalize_text(row.get("answer")) or normalize_text(row.get("raw_answer"))
    marked = re.findall(r"####\s*([^\n\r]+)", raw_answer)
    if marked:
        return _last_number(marked[-1])
    final_matches = list(
        re.finditer(
            r"Final\s+answer\s*[:：]\s*([^\n\r]+)",
            raw_answer,
            flags=re.IGNORECASE,
        )
    )
    if final_matches:
        return _last_number(final_matches[-1].group(1))
    return _last_number(raw_answer)


class Score(NamedTuple):
    text: str
    prediction: str
    prediction_norm: str
    target_norm: str
    correct: bool


def score_generation(raw_text: str, ground_truth: Any) -> Score:
    """Score the full response before any display-only truncation."""
    text = clean_generation_for_scoring(raw_text)
    prediction = _parse_clean_answer(text)
    pred = normalize_answer_str(prediction)
    target = normalize_answer_str(ground_truth)
    return Score(text, prediction, pred, target, bool(pred and pred == target))
