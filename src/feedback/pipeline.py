"""Command line entry point for the Coralstone feedback analysis prototype.

Examples
    python -m feedback.pipeline run --input data/sample_feedback.csv
    python -m feedback.pipeline topics --days 7
    python -m feedback.pipeline report --by hotel_id
    python -m feedback.pipeline review
    python -m feedback.pipeline retention
    python -m feedback.pipeline delete-guest --ids FB-1007
    python -m feedback.pipeline evaluate --absa data/labeled_aspects.csv --urgency data/labeled_urgency.csv
    python -m feedback.pipeline transcribe --audio-dir calls/ --hotel-id H07 --out data/calls.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .absa import load_absa_model
from .config import Config, load_config
from .ingest import LanguageIdentifier, deduplicate, load_feedback, mixed_language, remove_spam
from .redact import Redactor
from .review import add_business_days
from .sentences import split_sentences
from .store import Store
from .topics import discover_topics
from .urgency import load_urgency_model


def run_pipeline(cfg: Config, input_csv: str, actor: str = "pipeline", today: date | None = None) -> dict:
    store = Store(cfg.db_path)
    df = load_feedback(input_csv)
    total = len(df)

    already = store.known_ids()
    df = df[~df["feedback_id"].isin(already)]
    skipped = total - len(df)
    df, n_dupes = deduplicate(df, seen=store.known_fingerprints())
    df, n_spam = remove_spam(df)
    if df.empty:
        summary = {"input_rows": total, "already_processed_or_deleted": skipped, "duplicates_removed": n_dupes,
                   "spam_removed": n_spam, "comments_analyzed": 0}
        store.audit(actor, "pipeline_run", input=str(input_csv), **summary)
        store.close()
        return summary

    lid = LanguageIdentifier(cfg.path(cfg.models.get("fasttext_lid_path", "")), cfg.raw.get("languages", ["en", "es"]))
    df["language"] = df["text"].map(lid.detect)
    df["mixed_language"] = df["text"].map(lambda t: mixed_language(t, lid))

    redactor = Redactor(staff_names=cfg.staff_names())
    df["redacted_text"] = [redactor.redact(t, l) for t, l in zip(df["text"], df["language"])]
    df = df.drop(columns=["text"])            # the unredacted text goes no further

    absa = load_absa_model(cfg)
    urgency = load_urgency_model(cfg)
    review_conf = cfg.thresholds["review_confidence"]
    due_days = int(cfg.thresholds["review_business_days"])
    today = today or datetime.now(timezone.utc).date()

    n_sentences = n_results = n_urgent = 0
    urgent_results = urgency.predict(df["redacted_text"].tolist(), df["language"].tolist())
    for row, urg in zip(df.to_dict("records"), urgent_results):
        store.save_comment(row)
        sentences = split_sentences(row["redacted_text"])
        if row["mixed_language"]:   # score each sentence in its own language
            langs = [(lambda l: row["language"] if l == "other" else l)(lid.detect(s)) for s in sentences]
        else:
            langs = [row["language"]] * len(sentences)
        for idx, (sent, results) in enumerate(zip(sentences, absa.predict(sentences, langs))):
            store.save_sentence_results(row["feedback_id"], idx, sent, results, absa.name, review_conf)
            n_results += len(results)
        n_sentences += len(sentences)
        if urg.urgent:
            store.enqueue_review(row["feedback_id"], row["hotel_id"], urg.category, urg.score,
                                 add_business_days(today, due_days))
            n_urgent += 1
    store.commit()

    summary = {
        "input_rows": total, "already_processed_or_deleted": skipped, "duplicates_removed": n_dupes,
        "spam_removed": n_spam, "comments_analyzed": len(df), "sentences": n_sentences,
        "aspect_results": n_results, "flagged_for_review": n_urgent,
        "languages": df["language"].value_counts().to_dict(), "mixed_language_comments": int(df["mixed_language"].sum()),
        "models": {"language_id": lid.backend, "redaction": redactor.backend, "absa": absa.name, "urgency": urgency.name},
    }
    store.audit(actor, "pipeline_run", input=str(input_csv), **{k: v for k, v in summary.items() if k != "languages"})
    store.close()
    return summary


def run_topics(cfg: Config, days: int, min_topic_size: int = 5, actor: str = "pipeline") -> pd.DataFrame:
    store = Store(cfg.db_path)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    neg = store.negative_sentences(since)
    keywords = {k.lower() for by_lang in cfg.aspects.values() for kws in by_lang.values() for k in kws}
    run = discover_topics(neg, keywords, min_topic_size=min_topic_size)
    if not run.topics.empty:
        store.save_topics(run.method, run.topics)
    store.audit(actor, "topic_run", method=run.method, sentences=len(neg), topics=len(run.topics))
    store.close()
    return run.topics


def main(argv=None):
    parser = argparse.ArgumentParser(prog="feedback", description="Coralstone feedback analysis prototype")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="analyze a CSV of feedback")
    p.add_argument("--input", required=True)
    p = sub.add_parser("topics", help="weekly topic discovery on negative sentences")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--min-topic-size", type=int, default=5)
    p = sub.add_parser("report", help="aspect results by hotel or team")
    p.add_argument("--by", choices=["hotel_id", "team"], default="hotel_id")
    p.add_argument("--days", type=int, default=None)
    sub.add_parser("review", help="list open items in the review queue")
    sub.add_parser("retention", help="delete comment text older than the retention period")
    p = sub.add_parser("delete-guest", help="handle a guest deletion request")
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--actor", default="privacy_team")
    p = sub.add_parser("evaluate", help="macro F1, urgency recall and bias tests")
    p.add_argument("--absa")
    p.add_argument("--urgency")
    p = sub.add_parser("transcribe", help="convert call recordings to a feedback CSV")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--hotel-id", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 80)

    if args.cmd == "run":
        print(json.dumps(run_pipeline(cfg, args.input), indent=2, default=str))
    elif args.cmd == "topics":
        topics = run_topics(cfg, args.days, args.min_topic_size)
        print(topics.to_string(index=False) if not topics.empty else "Not enough negative sentences for topic discovery.")
    elif args.cmd == "report":
        store = Store(cfg.db_path)
        print(store.aggregate(by=args.by, since_days=args.days).to_string(index=False))
    elif args.cmd == "review":
        store = Store(cfg.db_path)
        q = store.query("SELECT q.id, q.hotel_id, q.category, q.score, q.due_by, q.status, c.redacted_text "
                        "FROM review_queue q JOIN comments c USING (feedback_id) WHERE q.status = 'open' ORDER BY q.due_by")
        print(q.to_string(index=False) if not q.empty else "Review queue is empty.")
    elif args.cmd == "retention":
        n = Store(cfg.db_path).apply_retention(int(cfg.thresholds["retention_days"]))
        print(f"Cleared text from {n} comments older than {cfg.thresholds['retention_days']} days.")
    elif args.cmd == "delete-guest":
        n = Store(cfg.db_path).delete_guest_feedback(args.ids, args.actor)
        print(f"Deleted {n} comments; IDs added to the training exclusion list.")
    elif args.cmd == "evaluate":
        from .evaluate import run_evaluation
        print(json.dumps(run_evaluation(cfg, args.absa, args.urgency), indent=2))
    elif args.cmd == "transcribe":
        from .transcribe import transcribe_folder
        n = transcribe_folder(args.audio_dir, args.hotel_id, args.out, cfg.models.get("whisper_size", "small"))
        print(f"Transcribed {n} recordings to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
