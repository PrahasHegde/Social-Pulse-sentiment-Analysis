"""Unsupervised topic discovery for a batch of posts (a light take on BERTopic).

Pipeline:
1. **Embed.** MiniLM turns each post into a 384-d vector; similar meaning
   gives nearby vectors.
2. **Cluster.** K-Means on the L2-normalised vectors. For unit vectors,
   Euclidean distance is a monotonic function of cosine similarity. *k* is
   chosen automatically by the silhouette score, which measures how much
   closer points are to their own cluster than to the nearest other one.
3. **Label.** class-based TF-IDF (c-TF-IDF; Grootendorst, 2022) joins all
   documents in a cluster into one "class document". Terms frequent in this
   cluster but rare across clusters become its label.
4. **Project.** PCA to 2-D for a scatter plot of the semantic map.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score

from app.services.keywords import STOPWORDS

# The vectoriser tokenises "don't" into "don" + "t", so add those fragments too.
_STOP_TOKENS = sorted(STOPWORDS | {frag for w in STOPWORDS for frag in re.findall(r"[a-z]{2,}", w)})


def choose_k(x: np.ndarray, k_min: int = 2, k_max: int = 8) -> tuple[int, dict[int, float]]:
    n = len(x)
    # Rule of thumb k <= sqrt(n/2): with few posts, many tiny clusters are noise
    # even when the silhouette is marginally higher.
    k_max = min(k_max, max(k_min, int(np.sqrt(n / 2))))
    scores: dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        labels = KMeans(k, n_init=5, random_state=0).fit_predict(x)
        if len(set(labels)) > 1:
            scores[k] = float(silhouette_score(x, labels, metric="cosine", sample_size=min(n, 1000), random_state=0))
    best = max(scores, key=scores.get) if scores else k_min
    return best, scores


def ctfidf_labels(texts: list[str], assignments: np.ndarray, k: int, top_n: int = 5) -> list[list[str]]:
    class_docs = [" ".join(t for t, a in zip(texts, assignments) if a == c) for c in range(k)]
    vec = CountVectorizer(stop_words=_STOP_TOKENS, ngram_range=(1, 2), min_df=1,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    try:
        counts = vec.fit_transform(class_docs).toarray().astype(float)
    except ValueError:  # empty vocabulary
        return [[] for _ in range(k)]
    tf = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    avg_words = counts.sum() / k
    idf = np.log(1 + avg_words / np.maximum(counts.sum(0), 1))
    scores = tf * idf
    vocab = np.array(vec.get_feature_names_out())
    return [vocab[np.argsort(-row)[:top_n]].tolist() for row in scores]


def discover_topics(embeddings: np.ndarray, texts: list[str], labels: list[str]) -> dict | None:
    n = len(texts)
    if n < 12:
        return None
    k, silhouettes = choose_k(embeddings)
    assign = KMeans(k, n_init=10, random_state=0).fit_predict(embeddings)
    terms = ctfidf_labels(texts, assign, k)
    coords = PCA(2, random_state=0).fit_transform(embeddings)
    topics = []
    for c in range(k):
        idx = np.where(assign == c)[0]
        dist = {lbl: int(sum(labels[i] == lbl for i in idx)) for lbl in ("negative", "neutral", "positive")}
        centroid = embeddings[idx].mean(0)
        rep = idx[np.argsort(-(embeddings[idx] @ centroid))[:3]]  # posts closest to the centroid
        topics.append({
            "id": int(c),
            "label": ", ".join(terms[c][:3]) or f"Topic {c + 1}",
            "terms": terms[c],
            "size": int(len(idx)),
            "sentiment": dist,
            "net_sentiment": round(100 * (dist["positive"] - dist["negative"]) / max(len(idx), 1), 1),
            "examples": [texts[i][:220] for i in rep],
        })
    topics.sort(key=lambda t: -t["size"])
    return {
        "k": int(k),
        "silhouette": {str(kk): round(v, 4) for kk, v in silhouettes.items()},
        "topics": topics,
        "points": [{"x": round(float(coords[i, 0]), 4), "y": round(float(coords[i, 1]), 4),
                    "topic": int(assign[i]), "label": labels[i]} for i in range(n)],
    }
