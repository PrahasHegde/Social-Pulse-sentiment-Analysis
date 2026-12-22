"""Model registry: lazy loading, device placement and batched inference.

Each model is described by a :class:`ModelSpec`. Nothing is downloaded or
loaded until a request first needs it, so the API boots in about a second and
memory is only spent on the analyzers that are actually used. All forward
passes go through one lock: on a CPU box parallel forward passes just fight
over the same cores, so serialising them gives better tail latency.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from app.config import Settings, get_settings

log = logging.getLogger(__name__)

Task = Literal["single_label", "multi_label", "pair", "embedding"]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str
    task: Task
    description: str
    trained_on: str
    max_length: int | None = None  # model context limit (None = settings.max_tokens)


@dataclass
class LoadedModel:
    spec: ModelSpec
    tokenizer: object
    model: torch.nn.Module
    labels: list[str]
    load_seconds: float
    parameters: int
    calls: int = 0
    items: int = 0
    total_seconds: float = 0.0


def build_specs(s: Settings) -> dict[str, ModelSpec]:
    specs = [
        ModelSpec("sentiment", s.sentiment_model, "single_label",
                  "RoBERTa-base pretrained on 124M tweets, fine-tuned for 3-class sentiment",
                  "TweetEval sentiment (SemEval-2017)"),
        ModelSpec("sentiment_bertweet", s.bertweet_sentiment_model, "single_label",
                  "BERTweet-base (RoBERTa architecture pretrained on 850M English tweets), sentiment head",
                  "SemEval-2017 Task 4A", max_length=128),
        ModelSpec("sentiment_multilingual", s.multilingual_sentiment_model, "single_label",
                  "XLM-RoBERTa-base pretrained on 198M multilingual tweets, sentiment head",
                  "UMSAB (8 languages)"),
        ModelSpec("emotion", s.emotion_model, "multi_label",
                  "RoBERTa-base multi-label classifier over 27 emotions + neutral",
                  "GoEmotions (58k Reddit comments)"),
        ModelSpec("irony", s.irony_model, "single_label",
                  "RoBERTa-base tweet model fine-tuned for irony / sarcasm detection",
                  "TweetEval irony (SemEval-2018)"),
        ModelSpec("toxicity", s.toxicity_model, "multi_label",
                  "BERT-base multi-label toxicity classifier",
                  "Jigsaw Toxic Comment Classification"),
        ModelSpec("absa", s.absa_model, "pair",
                  "DeBERTa-v3-base sentence-pair model for aspect-based sentiment",
                  "SemEval-2014/15/16 ABSA + augmented review corpora"),
        ModelSpec("embedding", s.embedding_model, "embedding",
                  "MiniLM-L6 sentence encoder (384-d) for clustering & similarity",
                  "1B sentence pairs (contrastive)"),
    ]
    return {sp.key: sp for sp in specs}


LABEL_ALIASES = {"neg": "negative", "neu": "neutral", "pos": "positive", "label_0": "negative",
                 "label_1": "neutral", "label_2": "positive"}


def normalize_label(raw: object) -> str:
    """Models disagree on label spelling (NEG / negative / LABEL_0): map to one vocabulary."""
    lbl = str(raw).lower()
    return LABEL_ALIASES.get(lbl, lbl)


def resolve_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelRegistry:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.specs = build_specs(self.settings)
        self.device = resolve_device(self.settings.device)
        self._models: dict[str, LoadedModel] = {}
        self._load_lock = threading.Lock()
        self.infer_lock = threading.RLock()
        if self.settings.torch_threads > 0:
            torch.set_num_threads(self.settings.torch_threads)

    # ------------------------------------------------------------------ load
    def is_loaded(self, key: str) -> bool:
        return key in self._models

    def get(self, key: str) -> LoadedModel:
        if key in self._models:
            return self._models[key]
        with self._load_lock:  # double-checked locking: load each model once
            if key not in self._models:
                self._models[key] = self._load(self.specs[key])
        return self._models[key]

    def _load(self, spec: ModelSpec) -> LoadedModel:
        start = time.perf_counter()
        log.info("Loading %s (%s) on %s", spec.key, spec.model_id, self.device)
        tokenizer = AutoTokenizer.from_pretrained(spec.model_id)
        if spec.task == "embedding":
            model = AutoModel.from_pretrained(spec.model_id)
            labels: list[str] = []
        else:
            model = AutoModelForSequenceClassification.from_pretrained(spec.model_id)
            labels = [normalize_label(model.config.id2label[i]) for i in range(model.config.num_labels)]
        model.eval()
        if self.settings.quantize and self.device.type == "cpu":
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        elif self.device.type == "cuda":
            model = model.half()
        model.to(self.device)
        params = sum(p.numel() for p in model.parameters())
        elapsed = time.perf_counter() - start
        log.info("Loaded %s in %.1fs (%.0fM params)", spec.key, elapsed, params / 1e6)
        return LoadedModel(spec, tokenizer, model, labels, elapsed, params)

    def preload(self, keys: list[str] | None = None) -> None:
        for key in keys or list(self.specs):
            self.get(key)

    # ------------------------------------------------------------- inference
    def predict(
        self,
        key: str,
        texts: list[str],
        pairs: list[str] | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Return class probabilities, shape ``(len(texts), num_labels)``.

        * single-label heads -> softmax (probabilities sum to 1)
        * multi-label heads  -> sigmoid (each label is an independent yes/no)

        Texts are sorted by length before batching ("length bucketing") so each
        batch pads to a similar length, which avoids wasting compute on padding.
        """
        lm = self.get(key)
        n = len(texts)
        out = np.zeros((n, len(lm.labels)), dtype=np.float32)
        if n == 0:
            return out
        bs = batch_size or self.settings.batch_size
        order = np.argsort([len(t) for t in texts])
        start = time.perf_counter()
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            batch = [texts[j] for j in idx]
            batch_pairs = [pairs[j] for j in idx] if pairs is not None else None
            enc = lm.tokenizer(
                batch, batch_pairs, padding=True, return_tensors="pt",
                truncation="only_first" if pairs is not None else True,
                max_length=lm.spec.max_length or self.settings.max_tokens,
            ).to(self.device)
            with self.infer_lock, torch.inference_mode():
                logits = lm.model(**enc).logits.float()
            probs = torch.sigmoid(logits) if lm.spec.task == "multi_label" else torch.softmax(logits, -1)
            out[idx] = probs.cpu().numpy()
        self._track(lm, n, time.perf_counter() - start)
        return out

    def embed(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """Mean-pooled, L2-normalised sentence embeddings (cosine sim = dot product)."""
        lm = self.get("embedding")
        bs = batch_size or self.settings.batch_size
        vecs: list[np.ndarray] = []
        start = time.perf_counter()
        for i in range(0, len(texts), bs):
            enc = lm.tokenizer(texts[i:i + bs], padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(self.device)
            with self.infer_lock, torch.inference_mode():
                hidden = lm.model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            vecs.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        self._track(lm, len(texts), time.perf_counter() - start)
        return np.concatenate(vecs) if vecs else np.zeros((0, 384), dtype=np.float32)

    @staticmethod
    def _track(lm: LoadedModel, items: int, seconds: float) -> None:
        lm.calls += 1
        lm.items += items
        lm.total_seconds += seconds

    # ----------------------------------------------------------------- info
    def describe(self) -> list[dict]:
        rows = []
        for key, spec in self.specs.items():
            lm = self._models.get(key)
            rows.append({
                "key": key,
                "model_id": spec.model_id,
                "task": spec.task,
                "description": spec.description,
                "trained_on": spec.trained_on,
                "loaded": lm is not None,
                "labels": lm.labels if lm else [],
                "parameters_m": round(lm.parameters / 1e6, 1) if lm else None,
                "load_seconds": round(lm.load_seconds, 2) if lm else None,
                "items_processed": lm.items if lm else 0,
                "avg_ms_per_item": round(1000 * lm.total_seconds / lm.items, 2) if lm and lm.items else None,
            })
        return rows


_registry: ModelRegistry | None = None
_registry_lock = threading.Lock()


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = ModelRegistry()
    return _registry
