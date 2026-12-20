"""Step 4a: sentiment for each aspect mentioned in a sentence.

TransformerABSA loads the fine-tuned XLM-RoBERTa model from train/train_absa.py. It treats each
(sentence, aspect) pair as one classification with four labels: none, positive, negative, neutral.
LexiconABSA is a keyword baseline used for demos and as a fallback before a model is trained.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .config import Config

LABELS = ["none", "positive", "negative", "neutral"]
CONTRAST = r"\b(but|although|though|however|yet|while|pero|aunque|sin embargo|mientras)\b|[;,]"


@dataclass
class AspectResult:
    aspect: str
    sentiment: str        # positive | negative | neutral
    confidence: float     # 0..1


def aspect_label(name: str) -> str:
    return name.replace("_", " ")


# --------------------------------------------------------------------------- baseline
class LexiconABSA:
    name = "lexicon-baseline"

    def __init__(self, cfg: Config):
        self.aspects = cfg.aspects
        lex = cfg.raw["lexicon"]
        self.pos = {k: set(v) for k, v in lex["positive"].items()}
        self.neg = {k: set(v) for k, v in lex["negative"].items()}
        self.negators = {k: set(v) for k, v in lex["negators"].items()}
        self.sarcasm = lex["sarcasm_cues"]
        self._kw = {
            a: {lang: re.compile(r"(?<![\w<])(" + "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True)) + r")(?![\w>])", re.I)
                for lang, kws in by_lang.items()}
            for a, by_lang in self.aspects.items()
        }

    def _clause_score(self, clause: str, lang: str) -> tuple[int, int]:
        tokens = re.findall(r"[\w']+|n't", clause.lower())
        pos = neg = 0
        for i, tok in enumerate(tokens):
            polarity = 1 if tok in self.pos.get(lang, ()) else -1 if tok in self.neg.get(lang, ()) else 0
            if not polarity:
                continue
            window = tokens[max(0, i - 3):i]
            if any(w in self.negators.get(lang, ()) or w.endswith("n't") for w in window):
                polarity = -polarity
            if polarity > 0:
                pos += 1
            else:
                neg += 1
        return pos, neg

    def predict_one(self, sentence: str, lang: str) -> list[AspectResult]:
        lang = lang if lang in ("en", "es") else "en"
        lowered = sentence.lower()
        sarcastic = any(cue in lowered for cue in self.sarcasm.get(lang, []))
        clauses = [c for c in re.split(CONTRAST, sentence, flags=re.I) if c and not re.fullmatch(CONTRAST, c, flags=re.I)]
        results: list[AspectResult] = []
        for aspect, by_lang in self._kw.items():
            pattern = by_lang.get(lang) or by_lang.get("en")
            hit_clauses = [c for c in clauses if pattern.search(c)]
            if not hit_clauses:
                continue
            pos = neg = 0
            for c in hit_clauses:
                p, n = self._clause_score(c, lang)
                pos, neg = pos + p, neg + n
            if sarcastic:
                results.append(AspectResult(aspect, "negative", 0.45))   # low confidence: send to a person
            elif pos and neg:
                results.append(AspectResult(aspect, "positive" if pos > neg else "negative", 0.50))
            elif pos or neg:
                strength = abs(pos - neg)
                results.append(AspectResult(aspect, "positive" if pos else "negative", min(0.9, 0.6 + 0.1 * strength)))
            else:
                results.append(AspectResult(aspect, "neutral", 0.60))
        return results

    def predict(self, sentences: list[str], languages: list[str]) -> list[list[AspectResult]]:
        return [self.predict_one(s, l) for s, l in zip(sentences, languages)]


# --------------------------------------------------------------------------- transformer
class TransformerABSA:
    name = "xlm-roberta-absa"

    def __init__(self, model_dir: str | Path, aspects: list[str], batch_size: int = 32):
        import torch  # type: ignore
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.name = f"absa:{self.model.config._name_or_path or model_dir}"
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.aspects = aspects
        self.batch_size = batch_size

    def predict(self, sentences: list[str], languages: list[str] | None = None) -> list[list[AspectResult]]:
        pairs = [(s, aspect_label(a)) for s in sentences for a in self.aspects]
        probs = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i:i + self.batch_size]
                enc = self.tokenizer([p[0] for p in batch], [p[1] for p in batch],
                                     truncation=True, max_length=128, padding=True, return_tensors="pt")
                probs.extend(self.torch.softmax(self.model(**enc).logits, dim=-1).tolist())
        out: list[list[AspectResult]] = []
        k = len(self.aspects)
        for si in range(len(sentences)):
            row = []
            for ai, aspect in enumerate(self.aspects):
                p = probs[si * k + ai]
                best = max(range(len(p)), key=p.__getitem__)
                label = self.id2label[best]
                if label != "none":
                    row.append(AspectResult(aspect, label, round(p[best], 4)))
            out.append(row)
        return out


def load_absa_model(cfg: Config):
    model_dir = cfg.path(cfg.models["absa_dir"])
    if (model_dir / "config.json").exists():
        try:
            return TransformerABSA(model_dir, cfg.aspect_names)
        except ImportError:
            pass
    return LexiconABSA(cfg)
