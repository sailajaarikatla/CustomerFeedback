"""Fine-tune XLM-RoBERTa for aspect sentiment (one model for English and Spanish).

Input CSV columns: sentence, aspect, label (positive|negative|neutral|none), language,
and optionally feedback_id (rows covered by a deletion request are dropped).

Each (sentence, aspect) pair is one example. Aspects not labeled for a sentence are added as
"none" examples so the model learns when an aspect is not mentioned.

    pip install -r requirements-ml.txt
    python train/train_absa.py --data data/labeled_aspects.csv --out models/absa

The paper plans about 6,000 labeled sentences across 12 aspects. The sample file in data/
only shows the format and is far too small to train a useful model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feedback.absa import LABELS, aspect_label  # noqa: E402
from feedback.config import load_config  # noqa: E402
from feedback.model_card import write_model_card  # noqa: E402
from feedback.store import Store  # noqa: E402


def expand_with_none(df: pd.DataFrame, aspects: list[str], none_per_sentence: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = [df]
    for sentence, g in df.groupby("sentence"):
        unlabeled = [a for a in aspects if a not in set(g["aspect"])]
        for a in rng.sample(unlabeled, min(none_per_sentence, len(unlabeled))):
            rows.append(pd.DataFrame([{"sentence": sentence, "aspect": a, "label": "none",
                                       "language": g["language"].iloc[0]}]))
    return pd.concat(rows, ignore_index=True)


def pick_device(torch) -> str:
    """NVIDIA GPU, Apple Silicon GPU (MPS) or CPU. The Trainer uses the same device automatically."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/absa")
    ap.add_argument("--config", default=None)
    ap.add_argument("--base", default=None, help="defaults to models.base_model in config.yaml")
    ap.add_argument("--preset", choices=["paper", "cpu"], default="paper",
                    help="cpu: smaller multilingual model, shorter inputs and fewer epochs for laptops without a GPU")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--none-per-sentence", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    cfg = load_config(args.config)
    device = pick_device(torch)
    if args.preset == "cpu":
        base = args.base or cfg.models.get("cpu_base_model", "distilbert-base-multilingual-cased")
        max_length = args.max_length or 64
        args.epochs = min(args.epochs, 3)
    else:
        base = args.base or cfg.models["base_model"]
        max_length = args.max_length or 128
    print(f"Training {base} on {device} (max_length={max_length}, epochs={args.epochs})")
    if device == "cpu" and args.preset == "paper":
        print("No GPU found. Training XLM-RoBERTa on a CPU is slow; consider --preset cpu or the Colab notebook.")
    aspects = cfg.aspect_names

    df = pd.read_csv(args.data)
    df["language"] = df["language"] if "language" in df else "en"
    if "feedback_id" in df and cfg.db_path.exists():
        excluded = Store(cfg.db_path).training_exclusions()
        df = df[~df["feedback_id"].isin(excluded)]
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise SystemExit(f"Unknown labels: {bad}")
    df = expand_with_none(df, aspects, args.none_per_sentence, args.seed)

    # Split by sentence so the same sentence never appears in both train and validation.
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    tr_idx, va_idx = next(split.split(df, groups=df["sentence"]))
    train_df, val_df = df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)

    label2id = {l: i for i, l in enumerate(LABELS)}
    tok = AutoTokenizer.from_pretrained(base)

    class PairData(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.enc = tok(frame["sentence"].tolist(), [aspect_label(a) for a in frame["aspect"]],
                           truncation=True, max_length=max_length)
            self.labels = [label2id[l] for l in frame["label"]]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[i])
            return item

    # "none" dominates, so weight the loss toward the sentiment labels.
    counts = train_df["label"].value_counts().reindex(LABELS, fill_value=0).values.astype(float)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(LABELS), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(pred):
        y_pred = pred.predictions.argmax(-1)
        y_true = pred.label_ids
        sentiment_ids = [label2id[l] for l in ("positive", "negative", "neutral")]
        return {"macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                "sentiment_macro_f1": f1_score(y_true, y_pred, labels=sentiment_ids, average="macro", zero_division=0)}

    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id)
    out = Path(args.out)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch * 2,
        weight_decay=0.01, warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1", save_total_limit=1,
        logging_steps=50, seed=args.seed, report_to=[])
    trainer = WeightedTrainer(model=model, args=targs, data_collator=DataCollatorWithPadding(tok), train_dataset=PairData(train_df),
                              eval_dataset=PairData(val_df), compute_metrics=compute_metrics)
    trainer.train()

    # Final scores by language, as the paper requires.
    preds = trainer.predict(PairData(val_df)).predictions.argmax(-1)
    val_df["pred"] = [LABELS[i] for i in preds]
    metrics = {lang: {"n": int(len(g)), "macro_f1": round(f1_score(g["label"], g["pred"], average="macro", zero_division=0), 3)}
               for lang, g in val_df.groupby("language")}
    metrics["all"] = {"n": int(len(val_df)), "macro_f1": round(f1_score(val_df["label"], val_df["pred"], average="macro", zero_division=0), 3)}

    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_model_card(out, f"Aspect sentiment ({base})",
                     "Assigns positive, negative or neutral sentiment to each of 12 hotel aspects mentioned in a sentence.",
                     base, {"training pairs": len(train_df), "validation pairs": len(val_df),
                            "languages": df["language"].value_counts().to_dict(), "aspects": ", ".join(aspects)},
                     metrics,
                     ["Sarcasm and mixed opinions are still misread at times; low-confidence results go to a person.",
                      "Spanish accuracy depends on the amount of Spanish training data; check the by-language scores.",
                      "Not validated for languages other than English and Spanish."])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
