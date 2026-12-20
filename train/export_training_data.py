"""Feedback loop: turn manager error reports into new labeled rows for the next retraining.

Writes rows in the same format as data/labeled_aspects.csv. Comments covered by a guest
deletion request, or whose text was cleared by the retention job, are never exported.

    python train/export_training_data.py --out data/corrections.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feedback.config import load_config  # noqa: E402
from feedback.store import Store  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corrections.csv")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    store = Store(load_config(args.config).db_path)
    df = store.query("""
        SELECT e.id AS report_id, r.feedback_id, r.sentence, r.aspect,
               COALESCE(e.correct_sentiment, 'none') AS label, c.language
        FROM error_reports e
        JOIN sentence_results r ON r.id = e.sentence_result_id
        JOIN comments c USING (feedback_id)
        WHERE e.used_for_training = 0 AND r.sentence IS NOT NULL
          AND r.feedback_id NOT IN (SELECT feedback_id FROM deletion_requests)""")
    if df.empty:
        print("No new corrections.")
        return
    df.drop(columns="report_id").to_csv(args.out, index=False)
    store.conn.executemany("UPDATE error_reports SET used_for_training = 1 WHERE id = ?",
                           [(int(i),) for i in df["report_id"]])
    store.commit()
    store.audit("training_export", "export_corrections", rows=len(df), out=args.out)
    print(f"Exported {len(df)} corrected labels to {args.out}. Review them, then add them to the training set.")


if __name__ == "__main__":
    main()
