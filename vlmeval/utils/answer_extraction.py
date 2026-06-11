import re


_FINAL_ANSWER_MARKER_PATTERN = re.compile(r'(?:^|\n)\s*final\s+answer\s*[:：]\s*', flags=re.IGNORECASE)

_TRAILING_STOP_PATTERNS = [
    r'<\|im_end\|>',
    r'<\|endoftext\|>',
    r'<\|end_of_text\|>',
    r'<\|end▁of▁sentence\|>',
    r'<\|end_of_sentence\|>',
    r'<｜end▁of▁sentence｜>',
]


def extract_answer_tag_content(prediction) -> str:
    """Return the last <answer>...</answer> block when present."""
    text = str(prediction)
    matches = re.findall(r'<answer>\s*(.*?)\s*</answer>', text, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return text
    return matches[-1].strip()


def _strip_trailing_stop_tokens(text: str) -> str:
    text = text.strip()
    changed = True
    while changed:
        changed = False
        for pattern in _TRAILING_STOP_PATTERNS:
            new_text = re.sub(rf'\s*{pattern}\s*$', '', text, flags=re.IGNORECASE).strip()
            if new_text != text:
                text = new_text
                changed = True
    return text


def extract_final_answer_content(prediction) -> str:
    """Return the content after the last `Final answer:` marker when present."""
    text = str(prediction)
    matches = list(_FINAL_ANSWER_MARKER_PATTERN.finditer(text))
    if not matches:
        return text
    return _strip_trailing_stop_tokens(text[matches[-1].end():])


def extract_special_prompt_answer(prediction) -> str:
    """Extract the answer format used by special-prompt SFT models."""
    text = extract_final_answer_content(prediction)
    text = extract_answer_tag_content(text)
    return _strip_trailing_stop_tokens(text)
