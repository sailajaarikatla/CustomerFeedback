"""Step 2 of the workflow: load feedback, remove duplicates and spam, identify language."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["feedback_id", "source", "hotel_id", "received_at", "text"]
OPTIONAL_COLUMNS = {"team": None, "star_rating": None}
SOURCES = {"review", "survey", "call", "social", "email"}

SPAM_PATTERNS = [
    r"https?://\S+.*https?://\S+",          # two or more links
    r"\b(buy now|click here|free followers|crypto|bitcoin|promo code|earn \$)\b",
    r"(.)\1{9,}",                            # a character repeated 10+ times
]


def load_feedback(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"feedback_id": str, "hotel_id": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input file is missing columns: {missing}")
    for col, default in OPTIONAL_COLUMNS.items():
        if col not in df.columns:
            df[col] = default
    df["text"] = df["text"].fillna("").astype(str)
    df["source"] = df["source"].str.lower().str.strip()
    unknown = set(df["source"]) - SOURCES
    if unknown:
        raise ValueError(f"Unknown source values: {sorted(unknown)}")
    df["received_at"] = pd.to_datetime(df["received_at"], utc=True)
    return df


def _fingerprint(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[^\w\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame, seen: set[str] | None = None) -> tuple[pd.DataFrame, int]:
    """Drop comments whose normalized text was already seen in this batch or an earlier one
    (e.g., the same review posted twice). Adds a `fingerprint` column (a hash, not the text)."""
    df = df.copy()
    df["fingerprint"] = df["text"].map(_fingerprint)
    keep = ~df["fingerprint"].duplicated(keep="first") & ~df["fingerprint"].isin(seen or set())
    return df[keep].copy(), int((~keep).sum())


def is_spam(text: str) -> bool:
    if len(text.split()) < 3:
        return True
    lowered = text.lower()
    return any(re.search(p, lowered) for p in SPAM_PATTERNS)


def remove_spam(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    mask = df["text"].map(is_spam)
    return df[~mask].copy(), int(mask.sum())


# ---------------------------------------------------------------- language ID
_ES_HINTS = {"el", "la", "los", "las", "de", "que", "y", "muy", "pero", "con", "por", "para",
             "una", "un", "habitación", "estaba", "fue", "nos", "es", "está", "no", "del"}
_EN_HINTS = {"the", "and", "was", "were", "very", "but", "with", "for", "room", "our", "we",
             "is", "it", "of", "to", "not", "this", "had", "my"}


class LanguageIdentifier:
    """Uses the fastText lid.176 model when available, otherwise a small word-list fallback."""

    def __init__(self, fasttext_model_path: str | Path | None = None, allowed=("en", "es")):
        self.allowed = set(allowed)
        self._ft = None
        if fasttext_model_path and Path(fasttext_model_path).is_file():
            try:
                import fasttext  # type: ignore
                self._ft = fasttext.load_model(str(fasttext_model_path))
            except Exception:  # pragma: no cover - optional dependency
                self._ft = None

    @property
    def backend(self) -> str:
        return "fasttext" if self._ft else "wordlist"

    def detect(self, text: str) -> str:
        if self._ft:
            try:
                labels, _ = self._ft.predict(text.replace("\n", " "), k=1)
                lang = labels[0].replace("__label__", "")
                return lang if lang in self.allowed else "other"
            except ValueError:   # some fasttext builds fail with NumPy 2; fall back to the word lists
                pass
        words = re.findall(r"[a-záéíóúñü]+", text.lower())
        es = sum(w in _ES_HINTS for w in words) + 2 * sum(ch in "ñáéíóú¿¡" for ch in text.lower())
        en = sum(w in _EN_HINTS for w in words)
        if es == en == 0:
            return "other"
        return "es" if es > en else "en"


def mixed_language(text: str, lid: LanguageIdentifier) -> bool:
    """Flag comments where sentences disagree on language."""
    parts = [p for p in re.split(r"[.!?]+", text) if len(p.split()) >= 3]
    langs = {lid.detect(p) for p in parts} - {"other"}
    return len(langs) > 1
