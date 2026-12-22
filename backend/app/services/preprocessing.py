"""Text normalisation and segmentation.

The Cardiff NLP Twitter models were trained on tweets in which every user
mention was replaced by ``@user`` and every link by ``http``. Applying the
*same* normalisation at inference time keeps the input distribution close to
what the model saw during training, which is one of the cheapest accuracy wins
available.
"""
from __future__ import annotations

import html
import re
import unicodedata

USER_RE = re.compile(r"(?<!\w)@\w{1,30}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
ELONGATION_RE = re.compile(r"(\w)\1{3,}")  # "soooooo" -> "sooo"
WHITESPACE_RE = re.compile(r"\s+")
HTML_TAG_RE = re.compile(r"<[^>]+>")

# Sentence boundary: terminal punctuation followed by space / end, or newlines.
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
# Contrastive discourse markers: sentiment frequently flips across them.
CONTRAST_RE = re.compile(r"\s*(?:,\s*)?\b(but|however|although|though|yet|whereas|except)\b\s*", re.IGNORECASE)

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0001F900-\U0001F9FF]"
)


def strip_html(text: str) -> str:
    """Remove HTML tags and unescape entities (used for scraped sources)."""
    text = re.sub(r"<p>|<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    return html.unescape(HTML_TAG_RE.sub("", text)).strip()


def split_hashtag(tag: str) -> str:
    """``BatteryLife`` -> ``Battery Life``; ``iphone15`` stays as-is."""
    return CAMEL_RE.sub(" ", tag)


def clean_text(text: str) -> str:
    """Normalise social-media noise the same way the training data was."""
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = URL_RE.sub("http", text)
    text = USER_RE.sub("@user", text)
    text = HASHTAG_RE.sub(lambda m: split_hashtag(m.group(1)), text)
    text = ELONGATION_RE.sub(lambda m: m.group(1) * 3, text)
    return WHITESPACE_RE.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text)]
    return [p for p in parts if p]


def split_clauses(sentence: str) -> list[str]:
    """Split a sentence on contrastive conjunctions ("X but Y" -> ["X", "but Y"])."""
    pieces: list[str] = []
    last = 0
    for m in CONTRAST_RE.finditer(sentence):
        if m.start() > last:
            pieces.append(sentence[last:m.start()].strip(" ,"))
        last = m.start()
    pieces.append(sentence[last:].strip(" ,"))
    return [p for p in pieces if len(p.split()) >= 2] or [sentence]


def chunk_text(text: str, max_words: int = 160) -> list[str]:
    """Group sentences into chunks that fit comfortably inside the model window.

    Transformers have a fixed context (512 tokens for RoBERTa, and these models
    were fine-tuned on short tweets). Instead of silently truncating long
    reviews we split them into sentence-aligned chunks, score each chunk and
    aggregate. ~160 words is roughly 200-230 BPE tokens.
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        if n > max_words:  # one gigantic "sentence": hard-split on words
            sw = sentence.split()
            for i in range(0, len(sw), max_words):
                chunks.append(" ".join(sw[i:i + max_words]))
            continue
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks
