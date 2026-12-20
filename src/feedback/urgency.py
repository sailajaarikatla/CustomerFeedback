"""Step 4c: flag comments about safety, health, pests, theft, harassment or discrimination.

The classifier is tuned for high recall (missing a serious comment is worse than a false
alarm), and every flag goes to a person in guest relations before it reaches a manager.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config


@dataclass
class UrgencyResult:
    urgent: bool
    score: float
    category: str | None


def calibrate_threshold(scores, labels, target_recall: float = 0.95) -> dict:
    """Highest threshold whose recall on validation data is at least target_recall."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0:
        raise ValueError("Validation data has no urgent examples.")
    best = {"threshold": float(scores.min()), "recall": 1.0, "precision": float(labels.mean())}
    for t in sorted(set(scores.tolist()), reverse=True):
        pred = scores >= t
        tp = int((pred & (labels == 1)).sum())
        recall = tp / labels.sum()
        if recall >= target_recall:
            precision = tp / max(1, pred.sum())
            best = {"threshold": float(t), "recall": float(recall), "precision": float(precision)}
            break
    return best


class KeywordUrgency:
    name = "keyword-baseline"

    def __init__(self, cfg: Config):
        self.threshold = 0.5
        self.rules = {
            cat: {lang: re.compile(r"\b(" + "|".join(re.escape(k) for k in kws) + r")\b", re.I) for lang, kws in by_lang.items()}
            for cat, by_lang in cfg.raw["urgency"].items()
        }

    def score(self, text: str, lang: str = "en") -> UrgencyResult:
        best_cat, best = None, 0.0
        for cat, by_lang in self.rules.items():
            for rule_lang, rx in by_lang.items():
                hits = len(rx.findall(text))
                if hits:
                    s = min(0.95, 0.6 + 0.15 * hits) if rule_lang == lang else 0.55
                    if s > best:
                        best_cat, best = cat, s
        return UrgencyResult(best >= self.threshold, round(best, 3), best_cat)

    def predict(self, texts: list[str], languages: list[str]) -> list[UrgencyResult]:
        return [self.score(t, l) for t, l in zip(texts, languages)]


class TransformerUrgency:
    """Binary XLM-RoBERTa classifier. The category comes from the keyword rules, if any match."""
    name = "xlm-roberta-urgency"

    def __init__(self, model_dir: str | Path, cfg: Config):
        import torch  # type: ignore
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.name = f"urgency:{self.model.config._name_or_path or model_dir}"
        cal = Path(model_dir) / "threshold.json"
        self.threshold = json.loads(cal.read_text())["threshold"] if cal.exists() else cfg.thresholds["urgency_threshold"]
        self.keywords = KeywordUrgency(cfg)

    def predict(self, texts: list[str], languages: list[str]) -> list[UrgencyResult]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tokenizer(texts[i:i + 32], truncation=True, max_length=256, padding=True, return_tensors="pt")
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1)[:, 1].tolist()
                for text, lang, p in zip(texts[i:i + 32], languages[i:i + 32], probs):
                    cat = self.keywords.score(text, lang).category
                    out.append(UrgencyResult(p >= self.threshold, round(p, 4), cat or ("unspecified" if p >= self.threshold else None)))
        return out


def load_urgency_model(cfg: Config):
    model_dir = cfg.path(cfg.models["urgency_dir"])
    if (model_dir / "config.json").exists():
        try:
            return TransformerUrgency(model_dir, cfg)
        except ImportError:
            pass
    return KeywordUrgency(cfg)
