"""The orchestrator: runs every analyzer and assembles a single report.

``analyze_many`` is fully vectorised across documents. It calls each model
once per batch, never once per post. That is the main reason a CSV of 1,000
posts now finishes in a minute or two, where the old dashboard made 1,000
separate HTTP calls.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.config import get_settings
from app.services import emotion as emotion_svc
from app.services import text_stats
from app.services.aspects import aggregate_by_category, extract_aspects
from app.services.explain import integrated_gradients
from app.services.keywords import rake
from app.services.preprocessing import chunk_text, clean_text, split_sentences
from app.services.registry import ModelRegistry, get_registry
from app.services.sentiment import LABELS, SENTIMENT_MODELS, Stacker, align_sentiment, combine

Analyzer = Literal["emotion", "irony", "toxicity", "aspects"]
ALL_ANALYZERS: tuple[str, ...] = ("emotion", "irony", "toxicity", "aspects")


@dataclass
class Options:
    mode: Literal["ensemble", "fast"] = "ensemble"
    analyzers: tuple[str, ...] = ALL_ANALYZERS
    explain: bool = True
    custom_aspects: list[str] = field(default_factory=list)


def resolve_strategy() -> str:
    s = get_settings()
    if s.ensemble_strategy != "auto":
        return s.ensemble_strategy
    path = s.artifacts_dir / "ensemble.json"
    return json.loads(path.read_text()).get("strategy", "mean") if path.exists() else "mean"


def sarcasm_signal(outputs: dict[str, np.ndarray], d: int) -> dict:
    """Irony score plus a high-precision sarcasm flag.

    The tweet-trained irony model is over-eager out of domain: sincere praise
    ("Brilliant team!") scores ~0.97, almost as high as real sarcasm. Sarcasm
    says something positive about a negative situation, so we require two
    things: a high irony score **and** the sentiment models disagreeing about
    polarity (one >= 0.4 positive, another >= 0.4 negative). On the TweetEval
    irony test split this rule has ~96% precision (7% recall), against 65%
    precision for ``irony >= 0.5``. With only one sentiment model (fast mode)
    we fall back to ``irony >= 0.9`` (~84% precision).
    """
    p_irony = float(outputs["irony"][d][1])
    members = [outputs[k][d] for k in SENTIMENT_MODELS if k in outputs]
    if len(members) >= 2:
        disagree = any(m[2] >= 0.4 for m in members) and any(m[0] >= 0.4 for m in members)
        flagged = p_irony >= 0.8 and disagree
        rule = "irony >= 0.8 and sentiment models disagree"
    else:
        disagree, flagged, rule = None, p_irony >= 0.9, "irony >= 0.9"
    return {"probability": round(p_irony, 4), "is_ironic": bool(flagged), "models_disagree": disagree, "rule": rule}


class SentimentAnalyzer:
    def __init__(self, registry: ModelRegistry | None = None, stacker: Stacker | None = None):
        self.registry = registry or get_registry()
        self.stacker = stacker if stacker is not None else Stacker.load(get_settings().artifacts_dir / "stacker.json")
        self.strategy = resolve_strategy()

    # -------------------------------------------------------------- helpers
    def _models_needed(self, opts: Options) -> list[str]:
        keys = {"sentiment"}
        if opts.mode == "ensemble":
            keys |= {"sentiment_bertweet", "sentiment_multilingual"}
            if self.strategy == "stacker" and self.stacker:
                keys |= self.stacker.required_models
        if "emotion" in opts.analyzers:
            keys.add("emotion")
        if "irony" in opts.analyzers:
            keys.add("irony")
        if "toxicity" in opts.analyzers:
            keys.add("toxicity")
        order = ["sentiment", "sentiment_bertweet", "sentiment_multilingual", "irony", "emotion", "toxicity"]
        return [k for k in order if k in keys]

    def _doc_level(self, key: str, chunks: list[str], owner: np.ndarray, weights: np.ndarray, n_docs: int) -> np.ndarray:
        """Score every chunk, then pool chunk scores back to documents.

        Toxicity uses max-pooling (one toxic paragraph makes the post toxic);
        everything else uses a length-weighted mean.
        """
        probs = self.registry.predict(key, chunks)
        if key.startswith("sentiment"):
            probs = align_sentiment(probs, self.registry.get(key).labels)
        out = np.zeros((n_docs, probs.shape[1]), dtype=np.float64)
        if key == "toxicity":
            for d in range(n_docs):
                out[d] = probs[owner == d].max(0)
        else:
            np.add.at(out, owner, probs * weights[:, None])
            out /= np.bincount(owner, weights=weights, minlength=n_docs)[:, None]
        return out

    # --------------------------------------------------------------- core
    def analyze_many(self, texts: list[str], opts: Options | None = None,
                     progress: Callable[[int], None] | None = None) -> list[dict]:
        opts = opts or Options()
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        cleaned = [clean_text(t) for t in texts]
        chunks, owner, weights = [], [], []
        for d, text in enumerate(cleaned):
            for c in chunk_text(text or "."):
                chunks.append(c)
                owner.append(d)
                weights.append(max(len(c.split()), 1))
        owner_arr, weight_arr = np.array(owner), np.array(weights, dtype=np.float64)
        timings["preprocess"] = (time.perf_counter() - t0) * 1000

        outputs: dict[str, np.ndarray] = {}
        for key in self._models_needed(opts):
            t = time.perf_counter()
            outputs[key] = self._doc_level(key, chunks, owner_arr, weight_arr, len(texts))
            timings[key] = (time.perf_counter() - t) * 1000

        final, method = combine(outputs, self.stacker, opts.mode, self.strategy)

        # ABSA: all (sentence, aspect) pairs of all docs in one batched call.
        aspect_rows: list[list[dict]] = [[] for _ in texts]
        if "aspects" in opts.analyzers:
            t = time.perf_counter()
            mentions = [(d, m) for d, text in enumerate(cleaned) for m in extract_aspects(text, opts.custom_aspects)]
            if mentions:
                absa = self.registry.get("absa")
                probs = self.registry.predict("absa", [m.sentence for _, m in mentions], pairs=[m.term for _, m in mentions])
                probs = align_sentiment(probs, absa.labels)
                for (d, m), p in zip(mentions, probs):
                    label = LABELS[int(p.argmax())]
                    aspect_rows[d].append({
                        "term": m.term, "category": m.category, "label": label,
                        "confidence": round(float(p.max()), 4),
                        "probabilities": {k: round(float(v), 4) for k, v in zip(LABELS, p)},
                        "evidence": m.sentence, "start": m.start, "end": m.end,
                    })
            timings["absa"] = (time.perf_counter() - t) * 1000

        reports = []
        for d, text in enumerate(texts):
            probs = final[d]
            label = LABELS[int(np.argmax(probs))]
            report: dict = {
                "text": text,
                "cleaned_text": cleaned[d],
                "sentiment": {
                    "label": label,
                    "confidence": round(float(probs.max()), 4),
                    "score": round(float(probs[2] - probs[0]), 4),  # polarity in [-1, 1]
                    "probabilities": {k: round(float(v), 4) for k, v in zip(LABELS, probs)},
                    "method": method,
                    "models": {
                        name: {k: round(float(v), 4) for k, v in zip(LABELS, outputs[key][d])}
                        for name, key in (("twitter-roberta", "sentiment"), ("bertweet", "sentiment_bertweet"),
                                          ("xlm-roberta", "sentiment_multilingual"))
                        if key in outputs
                    },
                },
            }
            if "emotion" in outputs and "emotion" in opts.analyzers:
                report["emotion"] = emotion_svc.summarize(outputs["emotion"][d], self.registry.get("emotion").labels)
            if "irony" in outputs and "irony" in opts.analyzers:
                report["irony"] = sarcasm_signal(outputs, d)
            if "toxicity" in outputs:
                tox_labels = self.registry.get("toxicity").labels
                scores = {k: round(float(v), 4) for k, v in zip(tox_labels, outputs["toxicity"][d])}
                report["toxicity"] = {"scores": scores, "is_toxic": scores.get("toxic", 0) >= 0.5,
                                      "max_label": max(scores, key=scores.get)}
            if "aspects" in opts.analyzers:
                rows = aspect_rows[d]
                polarities = {a["label"] for a in rows if a["confidence"] >= 0.6}
                report["aspects"] = rows
                report["aspect_categories"] = aggregate_by_category(rows)
                report["is_mixed"] = {"positive", "negative"} <= polarities
            reports.append(report)
        if progress:
            progress(len(texts))
        timings["total"] = (time.perf_counter() - t0) * 1000
        for r in reports:
            r["timings_ms"] = {k: round(v, 1) for k, v in timings.items()}
        return reports

    def analyze(self, text: str, opts: Options | None = None) -> dict:
        """Deep analysis of one text: core report + sentences, XAI, keywords and stats."""
        opts = opts or Options()
        report = self.analyze_many([text], opts)[0]
        cleaned = report["cleaned_text"]

        t = time.perf_counter()
        sentences = split_sentences(cleaned)
        if len(sentences) > 1:
            probs = align_sentiment(self.registry.predict("sentiment", sentences), self.registry.get("sentiment").labels)
            report["sentences"] = [
                {"text": s, "label": LABELS[int(p.argmax())], "score": round(float(p[2] - p[0]), 4),
                 "probabilities": {k: round(float(v), 4) for k, v in zip(LABELS, p)}}
                for s, p in zip(sentences, probs)
            ]
        else:
            report["sentences"] = [{"text": cleaned, "label": report["sentiment"]["label"],
                                    "score": report["sentiment"]["score"],
                                    "probabilities": report["sentiment"]["probabilities"]}]
        report["timings_ms"]["sentences"] = round((time.perf_counter() - t) * 1000, 1)

        if opts.explain:
            t = time.perf_counter()
            report["explanation"] = integrated_gradients(self.registry, cleaned, report["sentiment"]["label"])
            report["timings_ms"]["explain"] = round((time.perf_counter() - t) * 1000, 1)
        report["keywords"] = rake(cleaned)
        report["stats"] = text_stats.compute(text)
        report["timings_ms"]["total"] = round(sum(v for k, v in report["timings_ms"].items() if k != "total"), 1)
        return report


_analyzer: SentimentAnalyzer | None = None


def get_analyzer() -> SentimentAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentAnalyzer()
    return _analyzer


def reload_stacker() -> None:
    if _analyzer is not None:
        _analyzer.stacker = Stacker.load(get_settings().artifacts_dir / "stacker.json")
        _analyzer.strategy = resolve_strategy()
