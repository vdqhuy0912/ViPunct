"""Offsets always refer to the original Python string."""

import re
import unicodedata
from dataclasses import dataclass

MARKS = ("", ",", ".")
ASR_MARKS = (*MARKS, "?")
EXTENDED_MARKS = (*MARKS, "?", ":", "!")
IGNORE = -100

# Keep internal punctuation in structured tokens. Trailing marks belong to gaps.
WORD = re.compile(
    r"(?:https?://|www\.)[^\s<>]*[^\s.,!?;:\"'”)]"
    r"|[\w.+-]+@[\w.-]+\.\w+"
    r"|(?:[^\W\d_]\.){2,}|(?:TP|ThS|TS|PGS|GS|BS|Mr|Mrs)\."
    r"|\d+(?:[.,:/-]\d+)+"
    r"|[\w\u0300-\u036f]+(?:[-'][\w\u0300-\u036f]+)*",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Token:
    key: str
    end: int
    label: int


def tokenize(text, *, marks=MARKS):
    words = list(WORD.finditer(text))
    tokens = []
    for i, word in enumerate(words):
        stop = words[i + 1].start() if i + 1 < len(words) else len(text)
        gap = text[word.end() : stop]
        mark = gap.rstrip()
        # Freeze ambiguous gaps (quotes, ellipses, other punctuation, etc.).
        editable = mark in marks and not word.group().endswith(".")
        if not gap and stop < len(text):
            editable = False
        key = unicodedata.normalize("NFC", word.group()).lower()
        tokens.append(Token(key, word.end(), marks.index(mark) if editable else IGNORE))
    return tokens


def render(text, tokens, labels, *, marks=MARKS):
    parts = []
    cursor = 0
    for t, label in zip(tokens, labels, strict=True):
        if t.label == IGNORE:
            continue
        parts.extend((text[cursor : t.end], marks[label]))
        cursor = t.end + int(t.label != 0)
        if label == 0 and cursor < len(text) and not text[cursor].isspace():
            parts.append(" ")
    return "".join(parts) + text[cursor:]


def windows(n, size, overlap):
    """Yield context start/end and owned global gap range [left, right)."""
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < max_length")
    start = left = 0
    while start < n:
        end = min(start + size, n)
        right = n if end == n else end - (overlap + 1) // 2
        yield start, end, left, right
        if end == n:
            break
        start, left = end - overlap, right
