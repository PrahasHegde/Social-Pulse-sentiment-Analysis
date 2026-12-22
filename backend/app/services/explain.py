"""Explainable AI: Integrated Gradients for token attributions.

The previous version took the gradient norm at the input (a "saliency map").
That has two problems: a norm is always positive, so you cannot tell whether
a word pushed *towards* or *away from* the label; and plain gradients saturate,
so a word that clearly matters can get a near-zero gradient once the model is
already confident.

Integrated Gradients (Sundararajan et al., 2017) fixes both. It integrates the
gradient along a straight path from a *baseline* input x' (here every real
token is swapped for <pad> while <s> and </s> are kept) to the real input x:

    IG_i(x) = (x_i - x'_i) * ∫_0^1  ∂F(x' + α(x - x')) / ∂x_i  dα

We approximate the integral with an ``steps``-point midpoint Riemann sum,
evaluated in one batched forward/backward pass. IG satisfies *completeness*:
the attributions sum to F(x) - F(x'). The returned ``convergence_delta``
measures how far the approximation is from that identity, so a value near 0
means the explanation is numerically trustworthy.
"""
from __future__ import annotations

import logging

import torch

from app.services.registry import ModelRegistry

log = logging.getLogger(__name__)


def integrated_gradients(registry: ModelRegistry, text: str, target_label: str, steps: int = 32) -> dict | None:
    lm = registry.get("sentiment")
    tok, model = lm.tokenizer, lm.model
    try:
        target = lm.labels.index(target_label)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=128, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        input_ids = enc["input_ids"].to(registry.device)
        attention = enc["attention_mask"].to(registry.device)
        special = torch.tensor(tok.get_special_tokens_mask(input_ids[0].tolist(), already_has_special_tokens=True),
                               dtype=torch.bool, device=registry.device)
        baseline_ids = torch.where(special, input_ids[0], torch.tensor(tok.pad_token_id, device=registry.device))[None]

        emb = model.get_input_embeddings()
        with registry.infer_lock:
            with torch.no_grad():
                x = emb(input_ids).float()
                x0 = emb(baseline_ids).float()
                dtype = next(model.parameters()).dtype
                f_x = torch.softmax(model(inputs_embeds=x.to(dtype), attention_mask=attention).logits.float(), -1)[0, target]
                f_x0 = torch.softmax(model(inputs_embeds=x0.to(dtype), attention_mask=attention).logits.float(), -1)[0, target]

            alphas = ((torch.arange(steps, device=registry.device) + 0.5) / steps)[:, None, None]
            path = (x0 + alphas * (x - x0)).to(dtype).detach().requires_grad_(True)
            with torch.enable_grad():
                probs = torch.softmax(model(inputs_embeds=path, attention_mask=attention.expand(steps, -1)).logits.float(), -1)
                probs[:, target].sum().backward()
            avg_grad = path.grad.float().mean(0)  # (L, D)
        token_attr = ((x - x0)[0] * avg_grad).sum(-1)  # (L,)
        delta = float(token_attr.sum() - (f_x - f_x0))
    except Exception as exc:  # e.g. quantised models do not support autograd
        log.warning("Integrated Gradients failed: %s", exc)
        return None

    # Merge sub-word tokens back into whole words using character offsets.
    words: list[dict] = []
    for (start, end), score, is_special in zip(offsets, token_attr.tolist(), special.tolist()):
        if is_special or end <= start:
            continue
        if words and start == words[-1]["end"]:  # continuation of the same word
            words[-1]["end"] = end
            words[-1]["raw"] += score
        else:
            words.append({"start": start, "end": end, "raw": score})
    max_abs = max((abs(w["raw"]) for w in words), default=0.0) or 1.0
    for w in words:
        w["text"] = text[w["start"]:w["end"]]
        w["score"] = round(w["raw"] / max_abs, 4)
        w["raw"] = round(w["raw"], 5)
    return {
        "method": "integrated_gradients",
        "target": target_label,
        "steps": steps,
        "text": text,
        "tokens": words,
        "prob_input": round(float(f_x), 4),
        "prob_baseline": round(float(f_x0), 4),
        "convergence_delta": round(delta, 5),
    }
