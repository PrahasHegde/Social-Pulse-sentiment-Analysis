"""Cheap linguistic statistics that need no model."""
from __future__ import annotations

import re

from app.services.preprocessing import EMOJI_RE, HASHTAG_RE, URL_RE, USER_RE, split_sentences

VOWEL_GROUPS = re.compile(r"[aeiouy]+")


def syllables(word: str) -> int:
    word = word.lower().strip(".,!?;:'\"")
    if not word:
        return 0
    count = len(VOWEL_GROUPS.findall(word))
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1  # silent e
    return max(count, 1)


def compute(text: str) -> dict:
    words = re.findall(r"[A-Za-z']+", text)
    sentences = split_sentences(text) or [text]
    n_words = max(len(words), 1)
    n_syll = sum(syllables(w) for w in words)
    # Flesch Reading Ease: higher = easier (60-70 ~ plain English).
    flesch = 206.835 - 1.015 * (n_words / len(sentences)) - 84.6 * (n_syll / n_words)
    letters = [c for c in text if c.isalpha()]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "avg_word_length": round(sum(len(w) for w in words) / n_words, 2),
        "reading_ease": round(max(min(flesch, 100), 0), 1),
        "hashtags": len(HASHTAG_RE.findall(text)),
        "mentions": len(USER_RE.findall(text)),
        "urls": len(URL_RE.findall(text)),
        "emojis": len(EMOJI_RE.findall(text)),
        "exclamations": text.count("!"),
        "questions": text.count("?"),
        "uppercase_ratio": round(sum(c.isupper() for c in letters) / max(len(letters), 1), 3),
    }
