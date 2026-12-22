"""Corpus-level analytics over many per-post reports (batch jobs, live feeds)."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from app.services.keywords import sentiment_drivers
from app.services.registry import get_registry
from app.services.sentiment import LABELS
from app.services.topics import discover_topics

MIN_PER_BUCKET = 4


def net_sentiment(counts: dict[str, int]) -> float:
    """Net Sentiment Score: %positive - %negative, from -100 to +100."""
    total = sum(counts.values()) or 1
    return round(100 * (counts.get("positive", 0) - counts.get("negative", 0)) / total, 1)


def trend(dates: list[str | None], labels: list[str], scores: list[float]) -> list[dict]:
    df = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates), errors="coerce", utc=True), "label": labels, "score": scores})
    df = df.dropna(subset=["date"])
    if df.empty:
        return []
    # Pick the finest granularity that still averages >= MIN_PER_BUCKET posts per bucket:
    # 46 posts over 8 weeks gives weekly buckets, not 29 noisy daily ones.
    naive = df["date"].dt.tz_localize(None)
    bucketers = {
        "hour": naive.dt.floor("h"),
        "day": naive.dt.floor("D"),
        "week": naive.dt.to_period("W").dt.start_time,
        "month": naive.dt.to_period("M").dt.start_time,
    }
    for name, buckets in bucketers.items():
        if len(df) / max(buckets.nunique(), 1) >= MIN_PER_BUCKET or name == "month":
            df["bucket"] = buckets
            break
    rows = []
    for bucket, g in df.groupby("bucket"):
        counts = {lbl: int((g["label"] == lbl).sum()) for lbl in LABELS}
        rows.append({"bucket": bucket.isoformat(), **counts, "total": len(g),
                     "net_sentiment": net_sentiment(counts), "avg_score": round(float(g["score"].mean()), 4)})
    return rows


def summarize(reports: list[dict], dates: list[str | None] | None = None, topics: bool = True) -> dict:
    n = len(reports)
    if n == 0:
        return {"total": 0}
    labels = [r["sentiment"]["label"] for r in reports]
    scores = [r["sentiment"]["score"] for r in reports]
    conf = np.array([r["sentiment"]["confidence"] for r in reports])
    counts = {lbl: labels.count(lbl) for lbl in LABELS}

    summary: dict = {
        "total": n,
        "counts": counts,
        "net_sentiment": net_sentiment(counts),
        "avg_confidence": round(float(conf.mean()), 4),
        "avg_score": round(float(np.mean(scores)), 4),
        "confidence_histogram": np.histogram(conf, bins=10, range=(0.3, 1.0))[0].tolist(),
    }

    if all("emotion" in r for r in reports):
        ekman_keys = reports[0]["emotion"]["ekman"].keys()
        summary["emotions"] = {k: round(float(np.mean([r["emotion"]["ekman"][k] for r in reports])), 4) for k in ekman_keys}
        fine = Counter(e["label"] for r in reports for e in r["emotion"]["detected"])
        summary["top_emotions"] = [{"label": k, "count": v} for k, v in fine.most_common(10)]
    if all("irony" in r for r in reports):
        summary["irony_rate"] = round(sum(r["irony"]["is_ironic"] for r in reports) / n, 4)
    if all("toxicity" in r for r in reports):
        summary["toxicity_rate"] = round(sum(r["toxicity"]["is_toxic"] for r in reports) / n, 4)
    if all("aspects" in r for r in reports):
        matrix: dict[str, Counter] = defaultdict(Counter)
        terms: Counter = Counter()
        for r in reports:
            for a in r["aspects"]:
                matrix[a["category"]][a["label"]] += 1
                terms[(a["term"], a["label"])] += 1
        summary["aspects"] = sorted(
            [{"category": c, **{lbl: cnt.get(lbl, 0) for lbl in LABELS}, "total": sum(cnt.values()),
              "net_sentiment": net_sentiment(dict(cnt))} for c, cnt in matrix.items()],
            key=lambda row: -row["total"])
        summary["top_aspect_terms"] = [{"term": t, "label": lbl, "count": c} for (t, lbl), c in terms.most_common(15)]
        summary["mixed_rate"] = round(sum(r.get("is_mixed", False) for r in reports) / n, 4)

    summary["drivers"] = sentiment_drivers([r["cleaned_text"] for r in reports], labels)
    order = np.argsort(scores)
    pick = lambda idx: [{"index": int(i), "text": reports[i]["text"][:280], "score": scores[i],  # noqa: E731
                         "label": labels[i]} for i in idx]
    summary["most_negative"] = pick(order[:5])
    summary["most_positive"] = pick(order[::-1][:5])
    # Least-confident predictions: the natural "human review" queue (uncertainty sampling).
    summary["needs_review"] = pick(np.argsort(conf)[:5])

    if dates is not None:
        summary["trend"] = trend(dates, labels, scores)
    if topics and n >= 12:
        emb = get_registry().embed([r["cleaned_text"] for r in reports])
        summary["topics"] = discover_topics(emb, [r["cleaned_text"] for r in reports], labels)
    return summary
