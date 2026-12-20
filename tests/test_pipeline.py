"""Unit and end-to-end tests (keyword baseline, no GPU or model download needed).

    pytest -q
"""
from __future__ import annotations

import shutil
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feedback.absa import LexiconABSA  # noqa: E402
from feedback.config import load_config  # noqa: E402
from feedback.ingest import LanguageIdentifier, deduplicate, is_spam, load_feedback  # noqa: E402
from feedback.pipeline import run_pipeline, run_topics  # noqa: E402
from feedback.redact import Redactor  # noqa: E402
from feedback.review import add_business_days  # noqa: E402
from feedback.sentences import split_sentences  # noqa: E402
from feedback.store import Store  # noqa: E402
from feedback.urgency import KeywordUrgency, calibrate_threshold  # noqa: E402


@pytest.fixture()
def cfg(tmp_path):
    """Config pointing at a temporary database, with the real data files."""
    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "test.db")
    raw["staff_names_file"] = str(ROOT / "data" / "staff_names.txt")
    for key in ("absa_dir", "urgency_dir"):
        raw["models"][key] = str(tmp_path / "no_model")   # force the baseline
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    shutil.copytree(ROOT / "docs", tmp_path / "docs")
    return load_config(path)


# ----------------------------------------------------------------- redaction
def test_redaction_masks_guest_data_and_staff():
    r = Redactor(staff_names=["Kevin", "Maria"], use_presidio=False)
    out = r.redact("My name is Angela Brooks, loyalty number 88234511. Kevin in room 412 was rude. "
                   "Email jlee@example.com or call 404-555-0198.")
    for leaked in ("Angela", "88234511", "Kevin", "412", "jlee@example.com", "404-555-0198"):
        assert leaked not in out
    for tag in ("<PERSON>", "<LOYALTY_ID>", "<STAFF>", "<ROOM>", "<EMAIL>", "<PHONE>"):
        assert tag in out


def test_redaction_spanish():
    out = Redactor(use_presidio=False).redact("Me llamo Ana Ruiz, habitación 305, correo ana@example.com", "es")
    assert "Ana" not in out and "305" not in out and "ana@example.com" not in out


# ----------------------------------------------------------------- ingestion
def test_language_id():
    lid = LanguageIdentifier()
    assert lid.detect("The room was clean and the staff were friendly.") == "en"
    assert lid.detect("La habitación estaba sucia y el baño olía mal.") == "es"


def test_spam_and_duplicates():
    assert is_spam("Click here for free followers http://a.example http://b.example")
    assert is_spam("ok")
    assert not is_spam("The breakfast was cold this morning.")
    df = load_feedback(ROOT / "data" / "sample_feedback.csv")
    deduped, n = deduplicate(df)
    assert n == 1 and "FB-1029" not in set(deduped["feedback_id"])


def test_sentence_split_keeps_abbreviations():
    assert split_sentences("Dr. Smith was kind. The room was cold!") == ["Dr. Smith was kind.", "The room was cold!"]


# ----------------------------------------------------------------- models
def test_aspect_sentiment_example_from_paper(cfg):
    res = {r.aspect: r.sentiment for r in LexiconABSA(cfg).predict_one("The room was spotless but the Wi-Fi kept dropping.", "en")}
    assert res == {"cleanliness": "positive", "wifi": "negative"}


def test_sarcasm_goes_to_review(cfg):
    res = LexiconABSA(cfg).predict_one("Great, another cold shower.", "en")
    assert res and res[0].sentiment == "negative" and res[0].confidence < cfg.thresholds["review_confidence"]


def test_negation(cfg):
    res = {r.aspect: r.sentiment for r in LexiconABSA(cfg).predict_one("The room was not dirty at all.", "en")}
    assert res["cleanliness"] == "positive"


def test_urgency_keywords(cfg):
    u = KeywordUrgency(cfg)
    assert u.score("I found bed bugs on the mattress.").category == "pests"
    assert u.score("Encontramos cucarachas en el baño.", "es").urgent
    assert not u.score("The breakfast was cold.").urgent


def test_threshold_calibration_reaches_target_recall():
    scores = [0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 0.05]
    labels = [1, 1, 0, 1, 0, 0, 1, 0]
    cal = calibrate_threshold(scores, labels, 0.95)
    assert cal["recall"] >= 0.95 and cal["threshold"] == 0.1


def test_business_days_skip_weekends_and_holidays():
    assert add_business_days(date(2026, 12, 18), 3) == date(2026, 12, 23)   # Fri -> Wed
    assert add_business_days(date(2026, 12, 23), 3) == date(2026, 12, 29)   # skips Christmas and the weekend


# ----------------------------------------------------------------- end to end
def test_pipeline_end_to_end(cfg):
    summary = run_pipeline(cfg, str(ROOT / "data" / "sample_feedback.csv"), today=date(2026, 12, 18))
    assert summary["duplicates_removed"] == 1 and summary["spam_removed"] == 2
    assert summary["comments_analyzed"] == 31
    assert summary["flagged_for_review"] >= 5

    store = Store(cfg.db_path)
    text = " ".join(store.query("SELECT redacted_text FROM comments")["redacted_text"].dropna())
    for leaked in ("jlee@example.com", "404-555-0198", "Angela", "88234511", "Kevin", "Maria"):
        assert leaked not in text
    queue = store.query("SELECT category, due_by FROM review_queue")
    assert {"pests", "safety", "health", "discrimination"} <= set(queue["category"])
    assert set(queue["due_by"]) == {"2026-12-23"}

    # Results exist only by hotel or team.
    assert not store.aggregate("hotel_id").empty
    with pytest.raises(ValueError):
        store.aggregate("employee")

    # Running the same file again processes nothing new.
    again = run_pipeline(cfg, str(ROOT / "data" / "sample_feedback.csv"))
    assert again["comments_analyzed"] == 0


def test_topics_find_shuttle_complaints(cfg):
    run_pipeline(cfg, str(ROOT / "data" / "sample_feedback.csv"))
    topics = run_topics(cfg, days=3650, min_topic_size=3)
    assert topics["top_words"].str.contains("shuttle").any()


def test_retention_and_deletion(cfg):
    run_pipeline(cfg, str(ROOT / "data" / "sample_feedback.csv"))
    store = Store(cfg.db_path)
    cleared = store.apply_retention(days=90)
    assert cleared >= 2   # the August comments
    old = store.query("SELECT redacted_text FROM comments WHERE feedback_id = 'FB-0901'")
    assert old["redacted_text"].isna().all()
    assert not store.query("SELECT 1 FROM sentence_results WHERE feedback_id = 'FB-0901'").empty   # aggregates kept

    store.delete_guest_feedback(["FB-1007"], actor="test")
    assert store.query("SELECT 1 FROM comments WHERE feedback_id = 'FB-1007'").empty
    assert store.query("SELECT 1 FROM sentence_results WHERE feedback_id = 'FB-1007'").empty
    assert "FB-1007" in store.training_exclusions()
    assert run_pipeline(cfg, str(ROOT / "data" / "sample_feedback.csv"))["comments_analyzed"] == 0   # not re-imported
