"""Step 6: manager dashboard.

    streamlit run dashboard/app.py

Shows aspect trends by hotel or team, new topics, the review queue, and every score linked to
the anonymized comment it came from, with the model's confidence. Managers can report a wrong
result, which feeds the retraining loop.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feedback.config import load_config  # noqa: E402
from feedback.store import Store  # noqa: E402

st.set_page_config(page_title="Coralstone guest feedback", layout="wide")
cfg = load_config()
store = Store(cfg.db_path)   # one connection per script run (SQLite connections are not shared across threads)

st.title("Coralstone guest feedback")
st.info("Results are reported for hotels and teams only. They must not be used to evaluate individual employees.")

# ------------------------------------------------------------------ filters
hotels = store.query("SELECT DISTINCT hotel_id FROM comments ORDER BY hotel_id")["hotel_id"].tolist()
with st.sidebar:
    st.header("Filters")
    hotel = st.selectbox("Hotel", ["All hotels"] + hotels)
    days = st.slider("Period (days)", 7, 365, 90, step=7)
    group_by = st.radio("Group results by", ["hotel_id", "team"], format_func=lambda v: "Hotel" if v == "hotel_id" else "Team")
    user = st.text_input("Your name (for reports and reviews)", value="")

since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
hotel_sql, params = ("AND c.hotel_id = ?", [since, hotel]) if hotel != "All hotels" else ("", [since])

results = store.query(f"""
    SELECT r.id AS result_id, c.hotel_id, c.team, c.received_at, c.language, r.aspect, r.sentiment,
           r.confidence, r.needs_review, r.sentence, c.redacted_text AS comment, r.model
    FROM sentence_results r JOIN comments c USING (feedback_id)
    WHERE c.received_at >= ? {hotel_sql}""", params)

tab_aspects, tab_comments, tab_review, tab_topics, tab_about = st.tabs(
    ["Aspects", "Comments and evidence", "Review queue", "New topics", "Models and audit"])

# ------------------------------------------------------------------ aspects
with tab_aspects:
    if results.empty:
        st.write("No results for this period.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Aspect mentions", len(results))
        c2.metric("Negative share", f"{(results['sentiment'] == 'negative').mean():.0%}")
        c3.metric("Sent to a person (low confidence)", int(results["needs_review"].sum()))

        agg = (results.assign(neg=results["sentiment"].eq("negative"), pos=results["sentiment"].eq("positive"))
               .groupby("aspect").agg(mentions=("aspect", "size"), share_negative=("neg", "mean"),
                                      share_positive=("pos", "mean"), avg_confidence=("confidence", "mean"))
               .sort_values("share_negative", ascending=False))
        st.subheader("What guests complain about most")
        st.bar_chart(agg["share_negative"])
        st.dataframe(agg.style.format({"share_negative": "{:.0%}", "share_positive": "{:.0%}", "avg_confidence": "{:.2f}"}))

        st.subheader(f"Negative share by {'hotel' if group_by == 'hotel_id' else 'team'}")
        grouped = results.dropna(subset=[group_by])
        if grouped.empty:
            st.write("No team information for this period.")
        else:
            pivot = (grouped.assign(neg=grouped["sentiment"].eq("negative"))
                     .pivot_table(index=group_by, columns="aspect", values="neg", aggfunc="mean"))
            st.dataframe(pivot.style.format("{:.0%}", na_rep="").background_gradient(cmap="Reds", axis=None))

        st.subheader("Weekly trend")
        aspect = st.selectbox("Aspect", sorted(results["aspect"].unique()))
        trend = results[results["aspect"] == aspect].copy()
        trend["week"] = pd.to_datetime(trend["received_at"], format="ISO8601").dt.tz_localize(None).dt.to_period("W").dt.start_time
        st.line_chart(trend.assign(neg=trend["sentiment"].eq("negative")).groupby("week")["neg"].mean().rename("negative share"))

# ------------------------------------------------------------------ evidence
with tab_comments:
    f1, f2, f3 = st.columns(3)
    aspect_f = f1.multiselect("Aspect", sorted(results["aspect"].unique()) if not results.empty else [])
    sentiment_f = f2.multiselect("Sentiment", ["positive", "negative", "neutral"])
    low_only = f3.checkbox("Low confidence only")
    view = results.copy()
    if aspect_f:
        view = view[view["aspect"].isin(aspect_f)]
    if sentiment_f:
        view = view[view["sentiment"].isin(sentiment_f)]
    if low_only:
        view = view[view["needs_review"] == 1]
    st.caption("Every score links to the anonymized comment it came from. Text older than "
               f"{cfg.thresholds['retention_days']} days has been deleted.")
    st.dataframe(view[["result_id", "hotel_id", "aspect", "sentiment", "confidence", "sentence", "comment"]],
                 hide_index=True, width="stretch")

    st.subheader("Report a wrong result")
    with st.form("error_report"):
        rid = st.selectbox("Result ID", view["result_id"].tolist() if not view.empty else [])
        correct = st.selectbox("Correct sentiment", ["negative", "positive", "neutral", "aspect not mentioned"])
        if st.form_submit_button("Report"):
            if not user:
                st.error("Enter your name in the sidebar first.")
            elif rid is None:
                st.error("No result selected.")
            else:
                store.report_error(int(rid), user, None if correct == "aspect not mentioned" else correct)
                st.success("Thanks. The correction will be reviewed and used in the next retraining.")

# ------------------------------------------------------------------ review queue
with tab_review:
    queue = store.query(f"""
        SELECT q.id, q.hotel_id, q.category, q.score, q.due_by, q.status, q.reviewer, c.redacted_text AS comment
        FROM review_queue q JOIN comments c USING (feedback_id)
        WHERE 1=1 {"AND q.hotel_id = ?" if hotel != "All hotels" else ""}
        ORDER BY q.status = 'open' DESC, q.due_by""", [hotel] if hotel != "All hotels" else [])
    open_q = queue[queue["status"] == "open"]
    today = datetime.now(timezone.utc).date().isoformat()
    st.metric("Open items", len(open_q), delta=f"{int((open_q['due_by'] < today).sum())} overdue", delta_color="inverse")
    st.caption(f"Serious comments must be reviewed within {int(cfg.thresholds['review_business_days'])} business days "
               "and forwarded to the property manager if confirmed.")
    st.dataframe(queue, hide_index=True, width="stretch")
    with st.form("review_update"):
        qid = st.selectbox("Item", open_q["id"].tolist())
        action = st.radio("Decision", ["forwarded", "dismissed"],
                          format_func=lambda v: "Confirm and forward to manager" if v == "forwarded" else "Dismiss (false alarm)")
        notes = st.text_area("Notes")
        if st.form_submit_button("Save decision"):
            if not user:
                st.error("Enter your name in the sidebar first.")
            elif qid is None:
                st.error("No open item selected.")
            else:
                store.update_review(int(qid), action, user, notes)
                st.success("Saved.")

# ------------------------------------------------------------------ topics
with tab_topics:
    topics = store.query("SELECT * FROM topics WHERE run_at = (SELECT MAX(run_at) FROM topics) ORDER BY is_new DESC, size DESC")
    if topics.empty:
        st.write("No topic run yet. Run: python -m feedback.pipeline topics")
    else:
        st.caption(f"Latest weekly run: {topics['run_at'].iloc[0]} ({topics['method'].iloc[0]}). "
                   "Topics marked new do not match any of the 12 aspects; analysts can add them to the list.")
        st.dataframe(topics[["is_new", "size", "top_words", "examples"]], hide_index=True, width="stretch")

# ------------------------------------------------------------------ models and audit
with tab_about:
    st.write("Models used on the latest results:", ", ".join(sorted(results["model"].unique())) if not results.empty else "none")
    for name in ("absa", "urgency"):
        card = cfg.path(cfg.models[f"{name}_dir"]) / "MODEL_CARD.md"
        with st.expander(f"Model card: {name}"):
            st.markdown(card.read_text(encoding="utf-8") if card.exists() else "Not trained yet; the keyword baseline is in use.")
    st.subheader("Audit log")
    st.dataframe(store.query("SELECT ts, actor, action, details FROM audit_log ORDER BY id DESC LIMIT 200"),
                 hide_index=True, width="stretch")

store.close()
