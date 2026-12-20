"""Fine-tune XLM-RoBERTa to flag urgent comments, then pick a threshold for 95% recall.

Input CSV columns: text, urgent (0/1), language, and optionally feedback_id.

    python train/train_urgency.py --data data/labeled_urgency.csv --out models/urgency

The chosen threshold is saved to models/urgency/threshold.json and used by the pipeline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feedback.config import load_config  # noqa: E402
from feedback.model_card import write_model_card  # noqa: E402
from feedback.store import Store  # noqa: E402
from feedback.urgency import calibrate_threshold  # noqa: E402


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
    ap.add_argument("--out", default="models/urgency")
    ap.add_argument("--config", default=None)
    ap.add_argument("--base", default=None)
    ap.add_argument("--preset", choices=["paper", "cpu"], default="paper",
                    help="cpu: smaller multilingual model, shorter inputs and fewer epochs for laptops without a GPU")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import train_test_split
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(args.seed)
    cfg = load_config(args.config)
    device = pick_device(torch)
    if args.preset == "cpu":
        base = args.base or cfg.models.get("cpu_base_model", "distilbert-base-multilingual-cased")
        max_length = args.max_length or 128
        args.epochs = min(args.epochs, 3)
    else:
        base = args.base or cfg.models["base_model"]
        max_length = args.max_length or 256
    print(f"Training {base} on {device} (max_length={max_length}, epochs={args.epochs})")
    if device == "cpu" and args.preset == "paper":
        print("No GPU found. Training XLM-RoBERTa on a CPU is slow; consider --preset cpu or the Colab notebook.")
    target = float(cfg.thresholds["target_urgency_recall"])

    df = pd.read_csv(args.data)
    df["language"] = df["language"] if "language" in df else "en"
    if "feedback_id" in df and cfg.db_path.exists():
        df = df[~df["feedback_id"].isin(Store(cfg.db_path).training_exclusions())]
    train_df, val_df = train_test_split(df, test_size=0.25, stratify=df["urgent"], random_state=args.seed)
    train_df, val_df = train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(base)

    class TextData(torch.utils.data.Dataset):
        def __init__(self, frame):
            self.enc = tok(frame["text"].tolist(), truncation=True, max_length=max_length)
            self.labels = frame["urgent"].astype(int).tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[i])
            return item

    pos_weight = (len(train_df) - train_df["urgent"].sum()) / max(1, train_df["urgent"].sum())
    weights = torch.tensor([1.0, float(pos_weight)])

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def softmax_pos(logits):
        e = np.exp(logits - logits.max(-1, keepdims=True))
        return (e / e.sum(-1, keepdims=True))[:, 1]

    def compute_metrics(pred):
        return {"average_precision": average_precision_score(pred.label_ids, softmax_pos(pred.predictions))}

    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=2, id2label={0: "not_urgent", 1: "urgent"}, label2id={"not_urgent": 0, "urgent": 1})
    out = Path(args.out)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch * 2,
        weight_decay=0.01, warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="average_precision", save_total_limit=1,
        logging_steps=50, seed=args.seed, report_to=[])
    trainer = WeightedTrainer(model=model, args=targs, data_collator=DataCollatorWithPadding(tok), train_dataset=TextData(train_df),
                              eval_dataset=TextData(val_df), compute_metrics=compute_metrics)
    trainer.train()

    probs = softmax_pos(trainer.predict(TextData(val_df)).predictions)
    cal = calibrate_threshold(probs, val_df["urgent"].values, target)
    by_lang = {}
    for lang, g in val_df.assign(prob=probs).groupby("language"):
        pred = g["prob"] >= cal["threshold"]
        pos = g["urgent"] == 1
        by_lang[lang] = {"n": int(len(g)), "recall": round(float((pred & pos).sum() / max(1, pos.sum())), 3)}

    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "threshold.json").write_text(json.dumps(cal, indent=2))
    metrics = {"calibration": cal, "recall_by_language": by_lang, "target_recall": target}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_model_card(out, f"Urgent comment classifier ({base})",
                     "Flags comments about safety, health, pests, theft, harassment or discrimination for human review within three business days.",
                     base, {"training comments": len(train_df), "validation comments": len(val_df),
                            "urgent share": round(float(df["urgent"].mean()), 3)},
                     metrics,
                     ["Tuned for high recall, so many flags are false alarms; every flag is checked by guest relations.",
                      "The threshold must be recalibrated after each retraining.",
                      "Rare categories (for example harassment) may have few training examples."])
    print(json.dumps(metrics, indent=2))
    if cal["recall"] < target:
        print(f"WARNING: validation recall {cal['recall']:.2f} is below the {target:.0%} launch target.")


if __name__ == "__main__":
    main()
