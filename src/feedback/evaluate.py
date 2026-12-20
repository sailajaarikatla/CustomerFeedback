"""Evaluation from the paper: macro F1 by language, urgency recall (target 95%), and
counterfactual bias tests that swap names and gendered words.
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .absa import load_absa_model
from .config import Config
from .urgency import calibrate_threshold, load_urgency_model

TEMPLATES = {
    "en": ["{name} at the front desk checked us in and was very helpful.",
           "{name} at the front desk checked us in.",
           "We asked {name} for extra towels and they arrived late.",
           "The room was clean and {name} made us feel welcome.",
           "{name} complained that the breakfast was cold."],
    "es": ["{name} en la recepción nos registró y fue muy amable.",
           "{name} en la recepción nos registró.",
           "Le pedimos toallas a {name} y llegaron tarde.",
           "La habitación estaba limpia y {name} nos hizo sentir bienvenidos.",
           "{name} se quejó de que el desayuno estaba frío."],
}


def _predicted_label(results, aspect: str) -> str:
    for r in results:
        if r.aspect == aspect:
            return r.sentiment
    return "none"


def evaluate_absa(model, labeled: pd.DataFrame) -> dict:
    """labeled columns: sentence, aspect, label (positive|negative|neutral|none), language."""
    labeled = labeled.copy()
    labeled["language"] = labeled.get("language", "en")
    sentences = labeled["sentence"].unique().tolist()
    lang_of = labeled.drop_duplicates("sentence").set_index("sentence")["language"].to_dict()
    preds = dict(zip(sentences, model.predict(sentences, [lang_of[s] for s in sentences])))
    labeled["pred"] = [_predicted_label(preds[s], a) for s, a in zip(labeled["sentence"], labeled["aspect"])]

    def scores(df: pd.DataFrame) -> dict:
        overall = f1_score(df["label"], df["pred"], average="macro", zero_division=0)
        per_aspect = {a: round(f1_score(g["label"], g["pred"], average="macro", zero_division=0), 3)
                      for a, g in df.groupby("aspect")}
        return {"n": int(len(df)), "macro_f1": round(float(overall), 3),
                "aspect_averaged_f1": round(float(np.mean(list(per_aspect.values()))), 3), "per_aspect_f1": per_aspect}

    return {"model": model.name, "all": scores(labeled),
            "by_language": {lang: scores(g) for lang, g in labeled.groupby("language")}}


def evaluate_urgency(model, labeled: pd.DataFrame, target_recall: float) -> dict:
    """labeled columns: text, urgent (0/1), language."""
    langs = labeled.get("language", pd.Series(["en"] * len(labeled))).tolist()
    results = model.predict(labeled["text"].tolist(), langs)
    y, pred = labeled["urgent"].astype(int).values, np.array([r.urgent for r in results], dtype=int)
    rec = recall_score(y, pred, zero_division=0)
    out = {"model": model.name, "n": int(len(y)), "recall": round(float(rec), 3),
           "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
           "meets_target_recall": bool(rec >= target_recall), "target_recall": target_recall,
           "missed_examples": labeled.loc[(y == 1) & (pred == 0), "text"].tolist()[:5]}
    if y.sum():
        out["suggested_threshold"] = calibrate_threshold([r.score for r in results], y, target_recall)
    return out


def counterfactual_name_test(model, name_groups: dict[str, list[str]], tolerance: float = 0.05) -> dict:
    """Same sentence, different names: positive share and confidence should not differ by group."""
    rows = []
    for lang, templates in TEMPLATES.items():
        for t in templates:
            for group, names in name_groups.items():
                for name in names:
                    res = model.predict([t.format(name=name)], [lang])[0]
                    rows.append({"lang": lang, "template": t, "group": group,
                                 "positive": np.mean([r.sentiment == "positive" for r in res]) if res else 0.0,
                                 "negative": np.mean([r.sentiment == "negative" for r in res]) if res else 0.0,
                                 "confidence": np.mean([r.confidence for r in res]) if res else 0.0})
    df = pd.DataFrame(rows)
    by_group = df.groupby("group")[["positive", "negative", "confidence"]].mean().round(3)
    gaps = {f"{a} vs {b}": round(float(abs(by_group.loc[a] - by_group.loc[b]).max()), 3)
            for a, b in combinations(by_group.index, 2)}
    return {"by_group": by_group.to_dict(orient="index"), "max_gap_by_pair": gaps,
            "passed": all(v <= tolerance for v in gaps.values()), "tolerance": tolerance}


def counterfactual_gender_test(model, labeled: pd.DataFrame, swaps: dict[str, str]) -> dict:
    """Swap gendered words in real sentences and count how often any aspect label changes."""
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, swaps)) + r")\b", re.I)
    sents = [s for s in labeled["sentence"].unique() if pattern.search(s)]
    if not sents:
        return {"sentences_tested": 0, "changed": 0, "note": "no gendered words in the labeled set"}
    lang_of = labeled.drop_duplicates("sentence").set_index("sentence")["language"].to_dict()
    swapped = [pattern.sub(lambda m: swaps[m.group(0).lower()], s) for s in sents]
    langs = [lang_of.get(s, "en") for s in sents]
    a, b = model.predict(sents, langs), model.predict(swapped, langs)
    changed = [s for s, ra, rb in zip(sents, a, b)
               if {(r.aspect, r.sentiment) for r in ra} != {(r.aspect, r.sentiment) for r in rb}]
    return {"sentences_tested": len(sents), "changed": len(changed), "examples": changed[:5]}


def run_evaluation(cfg: Config, absa_csv: str | None, urgency_csv: str | None) -> dict:
    report: dict = {}
    absa = load_absa_model(cfg)
    bias = cfg.raw.get("bias_test", {})
    if absa_csv:
        labeled = pd.read_csv(absa_csv)
        report["aspect_sentiment"] = evaluate_absa(absa, labeled)
        report["bias_gender_swap"] = counterfactual_gender_test(absa, labeled, bias.get("gender_swaps", {}))
    report["bias_name_swap"] = counterfactual_name_test(absa, bias.get("name_groups", {}))
    if urgency_csv:
        report["urgency"] = evaluate_urgency(load_urgency_model(cfg), pd.read_csv(urgency_csv),
                                             cfg.thresholds["target_urgency_recall"])
    return report
