import json

import numpy as np

from app.services import text_stats
from app.services.aggregate import net_sentiment, summarize
from app.services.analyzer import Options, SentimentAnalyzer
from app.services.aspects import aggregate_by_category, extract_aspects
from app.services.emotion import summarize as summarize_emotion
from app.services.keywords import rake, sentiment_drivers
from app.services.preprocessing import chunk_text, clean_text, split_clauses, split_sentences
from app.services.sentiment import LABELS, Stacker, align_sentiment, build_features, combine


# ------------------------------------------------------------ preprocessing
def test_clean_text_normalises_social_noise():
    out = clean_text("Hey @nimbus_app check https://x.co/abc #BatteryLife sooooo bad &amp; slow")
    assert out == "Hey @user check http Battery Life sooo bad & slow"


def test_split_sentences_and_clauses():
    assert split_sentences("Great app! But slow. Why?") == ["Great app!", "But slow.", "Why?"]
    assert split_clauses("I love the design but the battery is awful") == ["I love the design", "but the battery is awful"]


def test_chunk_text_respects_budget():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = chunk_text(text, max_words=50)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 50 for c in chunks)
    assert " ".join(chunks).split() == text.split()  # nothing lost


# ------------------------------------------------------------------ aspects
def test_aspect_extraction_uses_word_boundaries():
    # old substring matching found "app" inside "happy" and "disappointed"
    assert extract_aspects("I am so happy and not disappointed") == []


def test_aspect_extraction_prefers_longest_term_and_custom_terms():
    mentions = extract_aspects("Battery life is bad. The hinge feels cheap.", custom=["hinge"])
    terms = {(m.term, m.category) for m in mentions}
    assert ("battery life", "Battery & Hardware") in terms
    assert ("battery", "Battery & Hardware") not in terms
    assert ("hinge", "Custom") in terms


def test_aggregate_by_category():
    rows = [
        {"category": "Performance", "term": "slow", "probabilities": {"negative": 0.9, "neutral": 0.05, "positive": 0.05}},
        {"category": "Performance", "term": "crash", "probabilities": {"negative": 0.7, "neutral": 0.2, "positive": 0.1}},
    ]
    (cat,) = aggregate_by_category(rows)
    assert cat["label"] == "negative" and cat["mentions"] == 2 and cat["terms"] == ["crash", "slow"]


# ----------------------------------------------------------------- emotion
def test_emotion_summary_rolls_up_to_ekman():
    labels = ["joy", "gratitude", "anger", "neutral"]
    out = summarize_emotion(np.array([0.1, 0.8, 0.3, 0.05]), labels)
    assert out["dominant"] == "gratitude"
    assert out["ekman"]["joy"] == 0.8  # max over the joy family
    assert [d["label"] for d in out["detected"]] == ["gratitude", "anger"]


# -------------------------------------------------------------- stacking
def _outputs(n=4, seed=0):
    rng = np.random.default_rng(seed)
    sm = lambda z: np.exp(z) / np.exp(z).sum(1, keepdims=True)  # noqa: E731
    return {
        "sentiment": sm(rng.normal(size=(n, 3))),
        "sentiment_multilingual": sm(rng.normal(size=(n, 3))),
        "irony": sm(rng.normal(size=(n, 2))),
        "emotion": 1 / (1 + np.exp(-rng.normal(size=(n, 28)))),
    }


def test_align_sentiment_reorders_columns():
    probs = np.array([[0.7, 0.2, 0.1]])  # positive, neutral, negative
    assert align_sentiment(probs, ["positive", "neutral", "negative"]).tolist() == [[0.1, 0.2, 0.7]]


def test_build_features_shapes():
    x, names = build_features(_outputs(), ["primary", "multilingual", "irony", "irony_x_primary", "emotion"])
    assert x.shape == (4, 3 + 3 + 1 + 3 + 28) == (4, len(names))
    assert np.isfinite(x).all()


def test_stacker_json_roundtrip_and_probabilities():
    groups = ["primary", "irony"]
    rng = np.random.default_rng(1)
    st = Stacker(groups=groups, mean=np.zeros(4), scale=np.ones(4), coef=rng.normal(size=(3, 4)),
                 intercept=np.zeros(3), classes=["negative", "neutral", "positive"], meta={})
    again = Stacker.from_json(json.loads(json.dumps(st.to_json())))
    p = again.predict_proba(_outputs())
    assert p.shape == (4, 3) and np.allclose(p.sum(1), 1)
    assert again.required_models == {"sentiment", "irony"}


def test_combine_fallbacks():
    out = _outputs()
    probs, method = combine(out, None, "fast")
    assert np.array_equal(probs, out["sentiment"]) and "single" in method
    probs, method = combine(out, None, "ensemble")
    assert np.allclose(probs, (out["sentiment"] + out["sentiment_multilingual"]) / 2) and method == "mean ensemble (2 models)"


# ------------------------------------------------------------- keywords
def test_rake_extracts_phrases():
    phrases = [k["phrase"] for k in rake("The battery life is terrible and the customer support is slow.")]
    assert "battery life" in phrases and "customer support" in phrases


def test_sentiment_drivers_separate_vocabularies():
    texts = ["crash again awful"] * 5 + ["love design great"] * 5
    labels = ["negative"] * 5 + ["positive"] * 5
    d = sentiment_drivers(texts, labels)
    assert d["negative"][0]["term"] in {"crash", "awful", "again"}
    assert d["positive"][0]["term"] in {"love", "design", "great"}


def test_text_stats():
    s = text_stats.compute("WOW this is great!!! @user #win 😀")
    assert s["exclamations"] == 3 and s["mentions"] == 1 and s["hashtags"] == 1 and s["emojis"] == 1


# ------------------------------------------------------------- analyzer
def test_analyzer_end_to_end_with_fake_models(fake_registry):
    an = SentimentAnalyzer(registry=fake_registry, stacker=None)
    report = an.analyze("I love the design but the battery drain is awful.", Options(explain=False))
    assert report["sentiment"]["label"] in LABELS
    by_term = {a["term"]: a["label"] for a in report["aspects"]}
    assert by_term == {"design": "positive", "battery": "negative"}
    assert report["is_mixed"] is True
    assert report["emotion"]["dominant"] in {"joy", "anger", "neutral"}
    assert len(report["sentences"]) == 1 and report["keywords"]


def test_analyze_many_batches_model_calls(fake_registry):
    an = SentimentAnalyzer(registry=fake_registry, stacker=None)
    an.analyze_many(["great"] * 10 + ["awful"] * 10, Options(analyzers=("emotion",), explain=False))
    sentiment_calls = [n for k, n in fake_registry.calls if k == "sentiment"]
    assert sentiment_calls == [20]  # one vectorised call, not 20


def test_long_text_is_chunked_and_pooled(fake_registry):
    an = SentimentAnalyzer(registry=fake_registry, stacker=None)
    long = " ".join(["This is great."] * 200)
    (r,) = an.analyze_many([long], Options(mode="fast", analyzers=(), explain=False))
    assert fake_registry.calls[0][1] > 1  # several chunks
    assert r["sentiment"]["label"] == "positive"


def test_corpus_summary(fake_registry):
    an = SentimentAnalyzer(registry=fake_registry, stacker=None)
    texts = ["great app love it"] * 8 + ["awful crash again"] * 6 + ["is there a dark mode"] * 4
    reports = an.analyze_many(texts, Options(explain=False))
    dates = [f"2026-09-{d:02d}" for d in range(1, 19)]
    s = summarize(reports, dates=dates)
    assert s["counts"] == {"negative": 6, "neutral": 4, "positive": 8}
    assert s["net_sentiment"] == net_sentiment(s["counts"]) == round(100 * 2 / 18, 1)
    assert s["trend"] and s["topics"]["k"] >= 2
    assert len(s["needs_review"]) == 5
