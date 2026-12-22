"""Step 1 of the accuracy pipeline: run every base model over TweetEval.

    cd backend
    python -m ml.collect_predictions              # full validation + test splits
    python -m ml.collect_predictions --limit 500  # quick smoke run

Predictions are cached as ``.npy`` files in ``ml/cache/``. Re-training the
meta-learner (``ml/train_stacker.py``) then takes seconds rather than the
~20 minutes of CPU inference this step needs.

Dataset: TweetEval sentiment (Barbieri et al., 2020), the SemEval-2017 Task 4A
tweets. Splits: train 45,615 / validation 2,000 / test 12,284.
Labels: 0 negative, 1 neutral, 2 positive.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from app.services.preprocessing import clean_text
from app.services.registry import get_registry
from app.services.sentiment import align_sentiment

CACHE = Path(__file__).parent / "cache"
MODELS = ["sentiment", "sentiment_bertweet", "sentiment_multilingual", "irony", "emotion"]


def load_split(split: str) -> pd.DataFrame:
    path = hf_hub_download("cardiffnlp/tweet_eval", f"sentiment/{split}-00000-of-00001.parquet", repo_type="dataset")
    return pd.read_parquet(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    CACHE.mkdir(exist_ok=True)
    reg = get_registry()
    throughput_file = CACHE / "throughput.json"
    timings = json.loads(throughput_file.read_text()) if throughput_file.exists() else {}
    for split in args.splits:
        df = load_split(split)
        if args.limit:
            df = df.sample(n=min(args.limit, len(df)), random_state=0).reset_index(drop=True)
        np.save(CACHE / f"labels_{split}.npy", df["label"].to_numpy())
        texts = [clean_text(t) for t in df["text"]]
        (CACHE / f"texts_{split}.json").write_text(json.dumps(texts))
        for key in args.models:
            out = CACHE / f"{key}_{split}.npy"
            if out.exists() and len(np.load(out)) == len(texts):
                print(f"[cache] {key}/{split}")
                continue
            t0 = time.perf_counter()
            probs = reg.predict(key, texts, batch_size=32)
            if key.startswith("sentiment"):
                probs = align_sentiment(probs, reg.get(key).labels)
            np.save(out, probs)
            dt = time.perf_counter() - t0
            timings[f"{key}/{split}"] = round(len(texts) / dt, 1)
            print(f"[done] {key}/{split}: {len(texts)} texts in {dt:.0f}s ({len(texts) / dt:.0f}/s)", flush=True)
    throughput_file.write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
