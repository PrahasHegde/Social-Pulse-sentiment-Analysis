"""Keyword extraction (RAKE) and corpus-level "sentiment drivers".

* :func:`rake` - Rapid Automatic Keyword Extraction (Rose et al., 2010) for a
  single document. Runs of non-stopwords form candidate phrases. Each word is
  scored by degree/frequency, which favours words that appear inside longer
  phrases, and a phrase's score is the sum of its word scores. It needs no
  model and works on any domain.
* :func:`sentiment_drivers` - the words that most separate negative posts from
  positive ones in a corpus. We use the weighted log-odds ratio with an
  informative Dirichlet prior (Monroe, Colaresi & Quinn, 2008) and z-score the
  result, so rare words with noisy counts do not dominate the way they do
  with raw frequency ratios.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below between
both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from
further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor
not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should
shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd
they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were
weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you
you'd you'll you're you've your yours yourself yourselves just also really get got im ive dont cant u ur lol rt
user http amp via one even still much many would will like
since two three new time times bit last now first every day days week weeks month year back ago lot thing things
way anyone anything someone something everyone everything else already always never ever yet today tomorrow
""".split())

WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z'\-]+")
PHRASE_SPLIT_RE = re.compile(r"[.,!?;:()\[\]\"“”…\n]|\s-\s")


def tokenize(text: str) -> list[str]:
    return [w.lower().strip("'-") for w in WORD_RE.findall(text)]


def rake(text: str, top_k: int = 8, max_words: int = 3) -> list[dict]:
    phrases: list[list[str]] = []
    for fragment in PHRASE_SPLIT_RE.split(text):
        current: list[str] = []
        for word in tokenize(fragment):
            if word in STOPWORDS or len(word) < 2:
                if current:
                    phrases.append(current)
                current = []
            else:
                current.append(word)
        if current:
            phrases.append(current)
    phrases = [p for p in phrases if len(p) <= max_words]
    freq: Counter[str] = Counter()
    degree: Counter[str] = Counter()
    for p in phrases:
        for w in p:
            freq[w] += 1
            degree[w] += len(p)
    scores: dict[str, float] = {}
    for p in phrases:
        key = " ".join(p)
        scores[key] = sum(degree[w] / freq[w] for w in p)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [{"phrase": k, "score": round(v, 2)} for k, v in ranked]


def sentiment_drivers(texts: list[str], labels: list[str], top_k: int = 12, min_count: int = 2,
                      prior_scale: float = 0.5) -> dict:
    """Words over-represented in negative vs positive texts (and vice versa)."""
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()
    for t, lbl in zip(texts, labels):
        words = {w for w in tokenize(t) if w not in STOPWORDS and len(w) > 2}  # document frequency
        if lbl == "positive":
            pos_counts.update(words)
        elif lbl == "negative":
            neg_counts.update(words)
    # Informative Dirichlet prior: alpha_w is proportional to how common w is in
    # the pooled corpus, so frequent words need stronger evidence to stand out.
    prior = pos_counts + neg_counts
    alpha0 = prior_scale * sum(prior.values())
    n_pos, n_neg = sum(pos_counts.values()), sum(neg_counts.values())
    rows = []
    for w, prior_w in prior.items():
        if prior_w < min_count:
            continue
        yp, yn = pos_counts[w], neg_counts[w]
        aw = prior_scale * prior_w
        # log-odds of w in each group, smoothed by the prior
        delta = (math.log((yp + aw) / (n_pos + alpha0 - yp - aw))
                 - math.log((yn + aw) / (n_neg + alpha0 - yn - aw)))
        var = 1 / (yp + aw) + 1 / (yn + aw)  # approximate variance of delta
        rows.append((w, delta / math.sqrt(var), yp, yn))
    rows.sort(key=lambda r: r[1])
    fmt = lambda r: {"term": r[0], "z": round(r[1], 2), "positive_docs": r[2], "negative_docs": r[3]}  # noqa: E731
    return {
        "negative": [fmt(r) for r in rows[:top_k] if r[1] < 0],
        "positive": [fmt(r) for r in reversed(rows[-top_k:]) if r[1] > 0],
    }
