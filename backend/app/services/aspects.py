"""Aspect-Based Sentiment Analysis (ABSA).

Document-level sentiment hides the most useful signal in a review: "Love the
camera, battery life is terrible" is *mixed*, not negative. ABSA works in
two stages:

1. **Aspect term extraction.** Find which things are talked about. We match a
   curated taxonomy of terms, mapped to business categories, with
   word-boundary regexes. Users can also pass their own aspect terms.
2. **Aspect sentiment classification.** For each (sentence, aspect) pair a
   DeBERTa-v3 model, fine-tuned on SemEval ABSA data, predicts how the
   sentence feels *about that aspect*. The model takes the aspect as the
   second segment of a sentence pair: ``[CLS] sentence [SEP] aspect [SEP]``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.preprocessing import split_sentences

TAXONOMY: dict[str, list[str]] = {
    "Product & Design": ["ui", "ux", "design", "interface", "look", "layout", "screen", "display", "app",
                         "website", "dashboard", "theme", "dark mode", "build quality", "packaging"],
    "Performance": ["performance", "speed", "fast", "slow", "lag", "laggy", "crash", "crashes", "bug", "bugs",
                    "freeze", "loading", "load time", "responsive", "stability", "glitch", "latency"],
    "Battery & Hardware": ["battery", "battery life", "charging", "charger", "camera", "speaker", "keyboard",
                           "processor", "cpu", "gpu", "memory", "storage", "overheating", "heat", "sensor"],
    "Pricing & Value": ["price", "pricing", "cost", "expensive", "cheap", "value", "subscription", "fee",
                        "fees", "plan", "refund", "discount", "money", "worth"],
    "Customer Service": ["support", "customer service", "service", "staff", "agent", "help desk", "response time",
                         "representative", "team", "helpdesk", "chatbot"],
    "Delivery & Logistics": ["delivery", "shipping", "shipment", "courier", "arrived", "package", "order",
                             "tracking", "returns"],
    "Features": ["feature", "features", "update", "updates", "integration", "notifications", "sync", "search",
                 "settings", "login", "account", "api", "export"],
    "Security & Privacy": ["privacy", "security", "data", "password", "tracking ads", "permissions", "scam", "hack"],
    "Food & Hospitality": ["food", "taste", "menu", "waiter", "ambience", "atmosphere", "portion", "dish",
                           "room", "hotel", "breakfast", "coffee"],
    "Content & Quality": ["quality", "content", "story", "acting", "sound", "audio", "video", "graphics",
                          "documentation", "docs", "material"],
}

_TERM_TO_CATEGORY = {t: cat for cat, terms in TAXONOMY.items() for t in terms}
# Longest terms first so "battery life" wins over "battery".
_TERMS_SORTED = sorted(_TERM_TO_CATEGORY, key=len, reverse=True)


@dataclass
class AspectMention:
    term: str
    category: str
    sentence: str
    start: int
    end: int


def _pattern(term: str) -> re.Pattern:
    return re.compile(rf"(?<![\w-]){re.escape(term)}(?![\w-])", re.IGNORECASE)


_PATTERNS = {t: _pattern(t) for t in _TERMS_SORTED}


def extract_aspects(text: str, custom: list[str] | None = None, max_aspects: int = 12) -> list[AspectMention]:
    """Find aspect terms in ``text``; returns one mention per (term, sentence).

    Matching uses word boundaries: the previous version used substring search,
    so "app" matched inside "happy" and "disappointed".
    """
    mentions: list[AspectMention] = []
    seen: set[tuple[str, str]] = set()
    offset = 0
    custom_terms = [c.strip().lower() for c in (custom or []) if c.strip()]
    for sentence in split_sentences(text):
        sent_start = text.find(sentence, offset)
        offset = max(offset, sent_start)
        taken: list[tuple[int, int]] = []
        candidates = [(t, "Custom", _pattern(t)) for t in custom_terms] + \
                     [(t, _TERM_TO_CATEGORY[t], _PATTERNS[t]) for t in _TERMS_SORTED]
        for term, category, pat in candidates:
            for m in pat.finditer(sentence):
                if any(m.start() < e and s < m.end() for s, e in taken):  # overlaps a longer term
                    continue
                key = (term, sentence)
                if key in seen:
                    continue
                seen.add(key)
                taken.append((m.start(), m.end()))
                mentions.append(AspectMention(term, category, sentence, sent_start + m.start(), sent_start + m.end()))
    return mentions[:max_aspects]


def aggregate_by_category(aspects: list[dict]) -> list[dict]:
    """Average per-mention probabilities into one score per category."""
    buckets: dict[str, list[dict]] = {}
    for a in aspects:
        buckets.setdefault(a["category"], []).append(a)
    out = []
    for cat, items in buckets.items():
        probs = {k: sum(i["probabilities"][k] for i in items) / len(items) for k in ("negative", "neutral", "positive")}
        label = max(probs, key=probs.get)
        out.append({"category": cat, "label": label, "mentions": len(items),
                    "probabilities": {k: round(v, 4) for k, v in probs.items()},
                    "terms": sorted({i["term"] for i in items})})
    return sorted(out, key=lambda c: -c["mentions"])
