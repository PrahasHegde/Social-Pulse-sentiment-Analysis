"""Fine-grained emotion detection (GoEmotions, 27 emotions + neutral).

GoEmotions is *multi-label*: a comment can express gratitude and joy at the
same time. The head therefore uses an independent sigmoid per label instead of
a softmax, so scores do not compete and need not sum to one.

For a compact radar chart we also roll the 28 labels up into Ekman's six basic
emotions (+ neutral), following the mapping published with the dataset
(Demszky et al., 2020).
"""
from __future__ import annotations

import numpy as np

EKMAN_GROUPS: dict[str, list[str]] = {
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
            "relief", "pride", "admiration", "desire", "caring"],
    "anger": ["anger", "annoyance", "disapproval"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "fear": ["fear", "nervousness"],
    "disgust": ["disgust"],
    "neutral": ["neutral"],
}
DEFAULT_THRESHOLD = 0.25


def summarize(scores: np.ndarray, labels: list[str], threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Build the emotion part of a report from one row of sigmoid scores."""
    full = {lbl: round(float(s), 4) for lbl, s in zip(labels, scores)}
    ranked = sorted(full.items(), key=lambda kv: kv[1], reverse=True)
    detected = [{"label": k, "score": v} for k, v in ranked if v >= threshold and k != "neutral"]
    ekman = {group: round(max(full.get(m, 0.0) for m in members), 4) for group, members in EKMAN_GROUPS.items()}
    dominant = detected[0]["label"] if detected else "neutral"
    return {"scores": full, "detected": detected, "ekman": ekman, "dominant": dominant}
