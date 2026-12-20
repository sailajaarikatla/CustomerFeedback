"""Split redacted comments into sentences (English and Spanish punctuation)."""
from __future__ import annotations

import re

_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"“¿¡A-ZÁÉÍÓÚÑ<0-9])|\n+")
_ABBREV = re.compile(r"\b(Mr|Mrs|Ms|Dr|Sr|Sra|St|No|approx)\.$", re.IGNORECASE)


def split_sentences(text: str, min_words: int = 2) -> list[str]:
    pieces: list[str] = []
    buffer = ""
    for part in _SPLIT.split(text.strip()):
        part = part.strip()
        if not part:
            continue
        buffer = f"{buffer} {part}".strip() if buffer else part
        if _ABBREV.search(buffer):
            continue  # "Dr." is not the end of a sentence
        pieces.append(buffer)
        buffer = ""
    if buffer:
        pieces.append(buffer)
    return [p for p in pieces if len(p.split()) >= min_words]
