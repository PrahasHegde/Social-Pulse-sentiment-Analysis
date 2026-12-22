"""Optional step: fine-tune the sentiment model on your own labelled data.

    cd backend
    python -m ml.finetune --csv my_labels.csv --text-col text --label-col label --out models/my-sentiment
    # then serve it:
    SP_SENTIMENT_MODEL=models/my-sentiment uvicorn app.main:app

The pretrained model already does well on tweets. Fine-tuning pays off when
your domain differs (support tickets, app-store reviews, finance), *if* you
have a few hundred or more labelled examples. Labels must be negative /
neutral / positive (or 0 / 1 / 2).

The training loop is written out in plain PyTorch, without the HF ``Trainer``,
so every step is visible:

* AdamW with a small learning rate (2e-5) and weight decay, the standard
  recipe for fine-tuning BERT-family models;
* linear warm-up then linear decay, which avoids wrecking pretrained weights
  with large early updates;
* class-weighted cross-entropy for imbalanced label distributions;
* gradient clipping at 1.0;
* early stopping on validation macro-F1, keeping the best checkpoint.

With no ``--csv``, it trains on a sample of the TweetEval train split, which
is useful as a smoke test.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from app.config import get_settings
from app.services.preprocessing import clean_text
from app.services.sentiment import LABELS


def load_data(args) -> tuple[list[str], np.ndarray]:
    if args.csv:
        df = pd.read_csv(args.csv)
        raw = df[args.label_col]
        y = raw.map(lambda v: LABELS.index(str(v).lower()) if str(v).lower() in LABELS else int(v)).to_numpy()
        texts = df[args.text_col].astype(str).tolist()
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("cardiffnlp/tweet_eval", "sentiment/train-00000-of-00001.parquet", repo_type="dataset")
        df = pd.read_parquet(path).sample(n=args.limit or 2000, random_state=0)
        texts, y = df["text"].tolist(), df["label"].to_numpy()
    if args.limit:
        texts, y = texts[: args.limit], y[: args.limit]
    return [clean_text(t) for t in texts], y


def evaluate(model, loader, device) -> float:
    model.eval()
    preds, gold = [], []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop("labels")
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            preds += logits.argmax(-1).cpu().tolist()
            gold += labels.tolist()
    return f1_score(gold, preds, average="macro")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--base", default=get_settings().sentiment_model)
    ap.add_argument("--out", default="models/finetuned-sentiment")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    texts, y = load_data(args)
    x_tr, x_va, y_tr, y_va = train_test_split(texts, y, test_size=0.15, stratify=y, random_state=42)
    print(f"train={len(x_tr)} val={len(x_va)} device={device}")

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base).to(device)
    # The base model's label order must match ours, otherwise the head is scrambled.
    assert [model.config.id2label[i].lower() for i in range(3)] == LABELS, model.config.id2label

    def collate(rows):
        enc = tok([r[0] for r in rows], padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc["labels"] = torch.tensor([r[1] for r in rows])
        return enc

    train_dl = DataLoader(list(zip(x_tr, y_tr)), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(list(zip(x_va, y_va)), batch_size=64, collate_fn=collate)

    # Inverse-frequency class weights: rare classes count more in the loss.
    counts = np.bincount(y_tr, minlength=3).astype(float)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = args.epochs * math.ceil(len(train_dl))
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total_steps), total_steps)

    best, bad_epochs = evaluate(model, val_dl, device), 0
    print(f"epoch 0 (before fine-tuning): val macro-F1 = {best:.4f}")
    out = Path(args.out)
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(train_dl, 1):
            labels = batch.pop("labels").to(device)
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            running += loss.item()
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {running / step:.4f}", flush=True)
        f1 = evaluate(model, val_dl, device)
        print(f"epoch {epoch}: train loss {running / len(train_dl):.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, bad_epochs = f1, 0
            model.save_pretrained(out)
            tok.save_pretrained(out)
            print(f"  saved new best to {out}")
        else:
            bad_epochs += 1
            if bad_epochs > args.patience:
                print("  early stopping")
                break
    print(f"best val macro-F1 = {best:.4f}")


if __name__ == "__main__":
    main()
