"""Test fixtures.

The real models weigh about 3 GB, so unit and API tests use a ``FakeRegistry``
with the same interface that returns deterministic, keyword-driven
probabilities. The tests can then check the *plumbing* (chunking, pooling,
stacking, aggregation, HTTP contracts) quickly and without a network.
"""
from __future__ import annotations

import os
import tempfile
import threading
from types import SimpleNamespace

import numpy as np
import pytest

_tmp = tempfile.mkdtemp()
os.environ["SP_DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"

LABELS = {
    "sentiment": ["negative", "neutral", "positive"],
    "sentiment_multilingual": ["negative", "neutral", "positive"],
    "sentiment_bertweet": ["negative", "neutral", "positive"],
    "irony": ["non_irony", "irony"],
    "emotion": ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
                "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
                "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
                "remorse", "sadness", "surprise", "neutral"],
    "toxicity": ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
    "absa": ["negative", "neutral", "positive"],
}
POS = ("love", "great", "excellent", "fast", "thanks")
NEG = ("hate", "awful", "crash", "slow", "terrible", "drain")


def _polarity(text: str) -> np.ndarray:
    t = text.lower()
    pos, neg = sum(w in t for w in POS), sum(w in t for w in NEG)
    if pos > neg:
        return np.array([0.1, 0.2, 0.7])
    if neg > pos:
        return np.array([0.7, 0.2, 0.1])
    return np.array([0.15, 0.7, 0.15])


class FakeRegistry:
    def __init__(self):
        self.device = "cpu"
        self.infer_lock = threading.RLock()
        self.specs = {k: None for k in [*LABELS, "embedding"]}
        self.calls: list[tuple[str, int]] = []

    def get(self, key):
        return SimpleNamespace(labels=LABELS[key])

    def is_loaded(self, key):
        return False

    def predict(self, key, texts, pairs=None, batch_size=None):
        self.calls.append((key, len(texts)))
        if key in ("sentiment", "sentiment_bertweet", "sentiment_multilingual"):
            return np.stack([_polarity(t) for t in texts]).astype(np.float32)
        if key == "absa":
            return np.stack([_polarity(_window(t, a)) for t, a in zip(texts, pairs)]).astype(np.float32)
        if key == "irony":
            return np.array([[0.1, 0.9] if "oh great" in t.lower() else [0.9, 0.1] for t in texts], dtype=np.float32)
        if key == "emotion":
            out = np.full((len(texts), 28), 0.02, dtype=np.float32)
            for i, t in enumerate(texts):
                out[i, LABELS["emotion"].index("joy" if _polarity(t)[2] > 0.5 else "anger" if _polarity(t)[0] > 0.5 else "neutral")] = 0.8
            return out
        if key == "toxicity":
            return np.array([[0.9 if "idiot" in t.lower() else 0.01] + [0.01] * 5 for t in texts], dtype=np.float32)
        raise KeyError(key)

    def embed(self, texts, batch_size=None):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(3, 16))
        vecs = np.stack([base[hash(t.split()[0]) % 3] + 0.05 * rng.normal(size=16) for t in texts])
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def describe(self):
        return []


def _window(sentence: str, aspect: str) -> str:
    """Fake ABSA: look only at the clause containing the aspect."""
    from app.services.preprocessing import split_clauses

    for clause in split_clauses(sentence):
        if aspect.lower() in clause.lower():
            return clause
    return sentence


@pytest.fixture
def fake_registry(monkeypatch):
    reg = FakeRegistry()
    import app.services.aggregate as aggregate
    import app.services.analyzer as analyzer
    import app.services.registry as registry

    monkeypatch.setattr(registry, "_registry", reg)
    monkeypatch.setattr(aggregate, "get_registry", lambda: reg)
    monkeypatch.setattr(analyzer, "_analyzer", analyzer.SentimentAnalyzer(registry=reg, stacker=None))
    monkeypatch.setattr(analyzer, "integrated_gradients", lambda *a, **k: None)
    return reg


@pytest.fixture
def client(fake_registry):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
