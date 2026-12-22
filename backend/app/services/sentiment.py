"""Sentiment ensembling: a mean ensemble (served) and a stacked meta-learner.

Why ensemble?
-------------
A single fine-tuned transformer has blind spots. Twitter-RoBERTa rates "Oh
great, another Monday. Just what I needed." as 97% positive, while BERTweet,
pretrained on different tweets with a different tokenizer, calls it 81%
negative. Models with different architectures and training data make
*different* mistakes, and averaging them cancels some of those mistakes.

Two combiners are implemented:

* **mean** (served by default): the average of the three sentiment models'
  probabilities. It has no parameters, so it cannot overfit and it is immune
  to label shift. It is +0.85 macro-F1 on TweetEval test, 95% CI [+0.32, +1.42].
* **stacker:** a multinomial logistic regression over base-model outputs plus
  irony/emotion features (Wolpert, 1992). It needs a held-out split that no
  base model trained on. BERTweet saw TweetEval validation, so on this
  benchmark the clean stacker could only use the other models, and its gain
  was not significant.

See ``ml/train_stacker.py`` and ``artifacts/benchmark.json``.

The feature definitions live in this module so that training and serving
build exactly the same features. A mismatch between the two (training/serving
skew) is a classic production ML bug.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LABELS = ["negative", "neutral", "positive"]
EPS = 1e-6
SENTIMENT_MODELS = ("sentiment", "sentiment_bertweet", "sentiment_multilingual")

# feature group -> base model it needs
GROUP_MODELS: dict[str, str] = {
    "primary": "sentiment",
    "bertweet": "sentiment_bertweet",
    "multilingual": "sentiment_multilingual",
    "irony": "irony",
    "emotion": "emotion",
    "irony_x_primary": "irony",  # also needs "sentiment"
}


def align_sentiment(probs: np.ndarray, labels: list[str]) -> np.ndarray:
    """Re-order a model's columns into the canonical ``LABELS`` order."""
    idx = [labels.index(lbl) for lbl in LABELS]
    return probs[:, idx]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def build_features(outputs: dict[str, np.ndarray], groups: list[str]) -> tuple[np.ndarray, list[str]]:
    """Turn raw base-model probabilities into a feature matrix.

    ``outputs`` maps registry keys to probability arrays. Sentiment arrays must
    already be aligned to ``LABELS``; irony is ``(n, 2)`` [non_irony, irony];
    emotion is ``(n, 28)`` independent sigmoid scores.

    We feed log-probabilities / logits rather than raw probabilities because a
    logistic-regression meta-learner is linear in log-odds space.
    """
    cols: list[np.ndarray] = []
    names: list[str] = []
    for g in groups:
        if g == "primary":
            cols.append(np.log(np.clip(outputs["sentiment"], EPS, 1)))
            names += [f"primary_logp_{c}" for c in LABELS]
        elif g == "bertweet":
            cols.append(np.log(np.clip(outputs["sentiment_bertweet"], EPS, 1)))
            names += [f"bertweet_logp_{c}" for c in LABELS]
        elif g == "multilingual":
            cols.append(np.log(np.clip(outputs["sentiment_multilingual"], EPS, 1)))
            names += [f"multilingual_logp_{c}" for c in LABELS]
        elif g == "irony":
            cols.append(_logit(outputs["irony"][:, 1:2]))
            names.append("irony_logit")
        elif g == "irony_x_primary":
            # interaction: lets a linear model learn "ironic AND looks positive"
            cols.append(outputs["irony"][:, 1:2] * outputs["sentiment"])
            names += [f"irony_x_primary_{c}" for c in LABELS]
        elif g == "emotion":
            cols.append(_logit(outputs["emotion"]))
            names += [f"emotion_logit_{i}" for i in range(outputs["emotion"].shape[1])]
        else:
            raise ValueError(f"unknown feature group {g!r}")
    return np.concatenate(cols, axis=1).astype(np.float64), names


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Stacker:
    """A multinomial logistic regression stored as plain JSON (no pickle).

    Pickled scikit-learn objects can execute arbitrary code on load and break
    across library versions. A few arrays in JSON avoid both problems, and
    inference is just ``softmax(((x - mean) / scale) @ W.T + b)``.
    """
    groups: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    classes: list[str]
    meta: dict

    @property
    def required_models(self) -> set[str]:
        req = {GROUP_MODELS[g] for g in self.groups}
        if "irony_x_primary" in self.groups:
            req.add("sentiment")
        return req

    def predict_proba(self, outputs: dict[str, np.ndarray]) -> np.ndarray:
        x, _ = build_features(outputs, self.groups)
        z = ((x - self.mean) / self.scale) @ self.coef.T + self.intercept
        probs = softmax(z)
        return probs[:, [self.classes.index(c) for c in LABELS]]

    def to_json(self) -> dict:
        return {
            "groups": self.groups,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "classes": self.classes,
            "meta": self.meta,
        }

    @classmethod
    def from_json(cls, d: dict) -> Stacker:
        return cls(
            groups=d["groups"], mean=np.array(d["mean"]), scale=np.array(d["scale"]),
            coef=np.array(d["coef"]), intercept=np.array(d["intercept"]),
            classes=d["classes"], meta=d.get("meta", {}),
        )

    @classmethod
    def load(cls, path: Path) -> Stacker | None:
        if not path.exists():
            log.warning("No stacker found at %s - falling back to probability averaging", path)
            return None
        return cls.from_json(json.loads(path.read_text()))


def combine(outputs: dict[str, np.ndarray], stacker: Stacker | None, mode: str,
            strategy: str = "mean") -> tuple[np.ndarray, str]:
    """Produce final sentiment probabilities and a short description of how."""
    members = [k for k in SENTIMENT_MODELS if k in outputs]
    if mode == "fast" or len(members) < 2:
        return outputs["sentiment"], "single model (twitter-roberta)"
    if strategy == "stacker" and stacker is not None and stacker.required_models <= outputs.keys():
        return stacker.predict_proba(outputs), "stacked ensemble (" + " + ".join(stacker.groups) + ")"
    return np.mean([outputs[k] for k in members], axis=0), f"mean ensemble ({len(members)} models)"
