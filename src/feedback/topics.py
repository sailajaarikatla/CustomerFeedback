"""Step 4b: weekly topic discovery on negative sentences, to catch problems no aspect covers.

Uses BERTopic with a multilingual sentence embedding model when installed
(pip install bertopic sentence-transformers). Otherwise falls back to TF-IDF + k-means.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

STOPWORDS_ES = {"el", "la", "los", "las", "de", "del", "que", "y", "en", "un", "una", "es", "muy", "pero",
                "con", "por", "para", "no", "se", "lo", "al", "nos", "fue", "estaba", "mi", "su", "más"}


@dataclass
class TopicRun:
    method: str
    topics: pd.DataFrame   # topic_id, size, top_words, examples, is_new


def _flag_new(top_words: list[str], aspect_keywords: set[str]) -> bool:
    return not any(w in aspect_keywords for w in top_words[:5])


def discover_topics(sentences: list[str], aspect_keywords: set[str], min_topic_size: int = 5,
                    use_bertopic: bool = True) -> TopicRun:
    def content_words(s: str) -> int:
        return len(re.findall(r"[^\W\d_]{3,}", re.sub(r"<[A-Z_]+>", " ", s)))
    sentences = [s for s in sentences if s and content_words(s) >= 4]   # skip "You can reach me at <EMAIL>."
    if len(sentences) < max(4, min_topic_size):
        return TopicRun("none", pd.DataFrame(columns=["topic_id", "size", "top_words", "examples", "is_new"]))

    if use_bertopic and len(sentences) >= 50:   # BERTopic's UMAP step needs a reasonable number of sentences
        try:
            from bertopic import BERTopic  # type: ignore
            model = BERTopic(embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
                             language="multilingual", min_topic_size=min_topic_size)
            assignments, _ = model.fit_transform(sentences)
            rows = []
            for tid in sorted(set(assignments)):
                if tid == -1:
                    continue  # outliers
                words = [w for w, _ in model.get_topic(tid)][:8]
                examples = [s for s, t in zip(sentences, assignments) if t == tid][:3]
                rows.append({"topic_id": int(tid), "size": int(sum(a == tid for a in assignments)),
                             "top_words": ", ".join(words), "examples": " | ".join(examples),
                             "is_new": _flag_new(words, aspect_keywords)})
            return TopicRun("bertopic", pd.DataFrame(rows))
        except ImportError:
            pass

    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

    cleaned = [re.sub(r"<[A-Z_]+>", " ", s) for s in sentences]
    vec = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS | STOPWORDS_ES), min_df=1, ngram_range=(1, 2))
    X = vec.fit_transform(cleaned)
    k = max(2, min(10, len(sentences) // min_topic_size))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    terms = vec.get_feature_names_out()
    rows = []
    for tid in range(k):
        members = [s for s, lab in zip(sentences, km.labels_) if lab == tid]
        if not members:
            continue
        top = km.cluster_centers_[tid].argsort()[::-1][:8]
        words = [terms[i] for i in top]
        rows.append({"topic_id": tid, "size": len(members), "top_words": ", ".join(words),
                     "examples": " | ".join(members[:3]), "is_new": _flag_new(words, aspect_keywords)})
    df = pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
    return TopicRun("tfidf-kmeans", df)
