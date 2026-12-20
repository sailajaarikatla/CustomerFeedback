"""Step 5: results store (SQLite), review queue, audit log, retention and deletion requests.

Only redacted text is ever stored. Results are aggregated by hotel and team, never by
individual employee.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS comments (
    feedback_id   TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    hotel_id      TEXT NOT NULL,
    team          TEXT,
    received_at   TEXT NOT NULL,
    language      TEXT,
    star_rating   REAL,
    redacted_text TEXT,              -- set to NULL by the 90-day retention job
    ingested_at   TEXT NOT NULL,
    fingerprint   TEXT               -- hash of normalized text, used only to drop duplicates
);
CREATE TABLE IF NOT EXISTS sentences (
    feedback_id   TEXT NOT NULL REFERENCES comments(feedback_id) ON DELETE CASCADE,
    sentence_idx  INTEGER NOT NULL,
    sentence      TEXT,              -- redacted; set to NULL by retention
    PRIMARY KEY (feedback_id, sentence_idx)
);
CREATE TABLE IF NOT EXISTS sentence_results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback_id   TEXT NOT NULL REFERENCES comments(feedback_id) ON DELETE CASCADE,
    sentence_idx  INTEGER NOT NULL,
    sentence      TEXT,              -- redacted; set to NULL by retention
    aspect        TEXT NOT NULL,
    sentiment     TEXT NOT NULL,
    confidence    REAL NOT NULL,
    needs_review  INTEGER NOT NULL DEFAULT 0,
    model         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_queue (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    feedback_id   TEXT NOT NULL REFERENCES comments(feedback_id) ON DELETE CASCADE,
    hotel_id      TEXT NOT NULL,
    category      TEXT,
    score         REAL NOT NULL,
    created_at    TEXT NOT NULL,
    due_by        TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'open',   -- open | forwarded | dismissed
    reviewer      TEXT,
    notes         TEXT
);
CREATE TABLE IF NOT EXISTS topics (
    run_at        TEXT NOT NULL,
    method        TEXT NOT NULL,
    topic_id      INTEGER NOT NULL,
    size          INTEGER NOT NULL,
    top_words     TEXT,
    examples      TEXT,
    is_new        INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS error_reports (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    sentence_result_id INTEGER NOT NULL,
    reported_by        TEXT NOT NULL,
    correct_sentiment  TEXT,
    created_at         TEXT NOT NULL,
    used_for_training  INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS deletion_requests (
    feedback_id   TEXT PRIMARY KEY,   -- excluded from all future training sets
    requested_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    actor   TEXT NOT NULL,
    action  TEXT NOT NULL,
    details TEXT
);
CREATE INDEX IF NOT EXISTS idx_results_aspect ON sentence_results(aspect);
CREATE INDEX IF NOT EXISTS idx_comments_hotel ON comments(hotel_id, received_at);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    # ------------------------------------------------------------------ audit
    def audit(self, actor: str, action: str, **details):
        self.conn.execute("INSERT INTO audit_log(ts, actor, action, details) VALUES (?,?,?,?)",
                          (now(), actor, action, json.dumps(details, default=str)))
        self.conn.commit()

    # ------------------------------------------------------------------ writes
    def known_ids(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT feedback_id FROM comments")} | \
               {r[0] for r in self.conn.execute("SELECT feedback_id FROM deletion_requests")}

    def known_fingerprints(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT fingerprint FROM comments WHERE fingerprint IS NOT NULL")}

    def save_comment(self, row: dict):
        self.conn.execute(
            "INSERT OR REPLACE INTO comments VALUES (?,?,?,?,?,?,?,?,?,?)",
            (row["feedback_id"], row["source"], row["hotel_id"], row.get("team"),
             pd.Timestamp(row["received_at"]).tz_convert("UTC").isoformat(),
             row.get("language"), row.get("star_rating"), row["redacted_text"], now(), row.get("fingerprint")))

    def save_sentence_results(self, feedback_id: str, idx: int, sentence: str, results, model: str, review_conf: float):
        self.conn.execute("INSERT OR REPLACE INTO sentences VALUES (?,?,?)", (feedback_id, idx, sentence))
        self.conn.executemany(
            "INSERT INTO sentence_results(feedback_id, sentence_idx, sentence, aspect, sentiment, confidence, needs_review, model) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [(feedback_id, idx, sentence, r.aspect, r.sentiment, r.confidence, int(r.confidence < review_conf), model)
             for r in results])

    def enqueue_review(self, feedback_id: str, hotel_id: str, category: str | None, score: float, due_by):
        self.conn.execute(
            "INSERT INTO review_queue(feedback_id, hotel_id, category, score, created_at, due_by) VALUES (?,?,?,?,?,?)",
            (feedback_id, hotel_id, category, score, now(), str(due_by)))

    def save_topics(self, method: str, df: pd.DataFrame):
        ts = now()
        self.conn.executemany(
            "INSERT INTO topics VALUES (?,?,?,?,?,?,?)",
            [(ts, method, int(r.topic_id), int(r.size), r.top_words, r.examples, int(bool(r.is_new))) for r in df.itertuples()])
        self.conn.commit()

    def report_error(self, sentence_result_id: int, reported_by: str, correct_sentiment: str | None):
        self.conn.execute(
            "INSERT INTO error_reports(sentence_result_id, reported_by, correct_sentiment, created_at) VALUES (?,?,?,?)",
            (sentence_result_id, reported_by, correct_sentiment, now()))
        self.conn.commit()
        self.audit(reported_by, "error_report", sentence_result_id=sentence_result_id, correct=correct_sentiment)

    def update_review(self, review_id: int, status: str, reviewer: str, notes: str = ""):
        assert status in {"open", "forwarded", "dismissed"}
        self.conn.execute("UPDATE review_queue SET status=?, reviewer=?, notes=? WHERE id=?", (status, reviewer, notes, review_id))
        self.conn.commit()
        self.audit(reviewer, "review_update", review_id=review_id, status=status)

    def commit(self):
        self.conn.commit()

    # ------------------------------------------------------------------ reads
    def query(self, sql: str, params=()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    def aggregate(self, by: str = "hotel_id", since_days: int | None = None) -> pd.DataFrame:
        """Share of positive / negative mentions per aspect, by hotel or by team (never by employee)."""
        if by not in {"hotel_id", "team"}:
            raise ValueError("Results are reported only by hotel_id or team.")
        where, params = "", []
        if since_days:
            where = "WHERE c.received_at >= ?"
            params.append((datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat())
        sql = f"""
            SELECT c.{by} AS grp, r.aspect,
                   COUNT(*) AS mentions,
                   ROUND(AVG(r.sentiment = 'positive'), 3) AS share_positive,
                   ROUND(AVG(r.sentiment = 'negative'), 3) AS share_negative,
                   ROUND(AVG(r.confidence), 3) AS avg_confidence
            FROM sentence_results r JOIN comments c USING (feedback_id)
            {where}
            GROUP BY c.{by}, r.aspect
            ORDER BY grp, share_negative DESC"""
        return self.query(sql, params)

    def negative_sentences(self, since_iso: str) -> list[str]:
        """Sentences for topic discovery: from comments that are negative overall (low star rating or
        at least one negative aspect), excluding sentences whose only results are positive."""
        sql = """
            SELECT DISTINCT s.sentence FROM sentences s JOIN comments c USING (feedback_id)
            WHERE s.sentence IS NOT NULL AND c.received_at >= ?
              AND (c.star_rating <= 2 OR s.feedback_id IN
                   (SELECT feedback_id FROM sentence_results WHERE sentiment = 'negative'))
              AND NOT EXISTS (SELECT 1 FROM sentence_results r
                              WHERE r.feedback_id = s.feedback_id AND r.sentence_idx = s.sentence_idx
                              GROUP BY r.feedback_id, r.sentence_idx
                              HAVING SUM(r.sentiment = 'positive') = COUNT(*))"""
        return [r[0] for r in self.conn.execute(sql, (since_iso,))]

    def training_exclusions(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT feedback_id FROM deletion_requests")}

    # ------------------------------------------------------------------ privacy
    def apply_retention(self, days: int, actor: str = "retention_job") -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        cur = self.conn.execute(
            "UPDATE comments SET redacted_text = NULL WHERE received_at < ? AND redacted_text IS NOT NULL", (cutoff,))
        n = cur.rowcount
        for table in ("sentence_results", "sentences"):
            self.conn.execute(
                f"UPDATE {table} SET sentence = NULL WHERE feedback_id IN "
                "(SELECT feedback_id FROM comments WHERE received_at < ?)", (cutoff,))
        self.conn.commit()
        self.audit(actor, "retention", cutoff=cutoff, comments_cleared=n)
        return n

    def delete_guest_feedback(self, feedback_ids: list[str], actor: str) -> int:
        """Deletion request (e.g., under the CCPA): remove the comment everywhere and block it from training."""
        n = 0
        for fid in feedback_ids:
            n += self.conn.execute("DELETE FROM comments WHERE feedback_id = ?", (fid,)).rowcount
            self.conn.execute("INSERT OR IGNORE INTO deletion_requests VALUES (?,?)", (fid, now()))
        self.conn.commit()
        self.audit(actor, "guest_deletion", feedback_ids=feedback_ids, deleted=n)
        return n
