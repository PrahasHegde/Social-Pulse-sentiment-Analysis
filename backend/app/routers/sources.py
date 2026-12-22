from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.schemas import SourceRequest
from app.services import aggregate, sources
from app.services.analyzer import Options, get_analyzer
from app.telemetry import observe_prediction

router = APIRouter(prefix="/api/sources", tags=["live sources"])


@router.get("")
def available() -> list[dict]:
    from app.config import get_settings

    s = get_settings()
    return [
        {"id": "bluesky", "name": "Bluesky", "query_label": "Search query", "placeholder": "iphone", "available": True},
        {"id": "hackernews", "name": "Hacker News", "query_label": "Search query", "placeholder": "rust", "available": True},
        {"id": "reddit", "name": "Reddit", "query_label": "Subreddit", "placeholder": "technology",
         "available": bool(s.reddit_client_id and s.reddit_client_secret)},
    ]


@router.post("/analyze")
def fetch_and_analyze(req: SourceRequest) -> dict:
    try:
        items = sources.fetch(req.source, req.query, req.limit)
    except sources.SourceError as exc:
        raise HTTPException(502, str(exc)) from exc
    if not items:
        return {"source": req.source, "query": req.query, "items": [], "summary": {"total": 0}}
    opts = Options(mode=req.mode, analyzers=("emotion", "irony", "toxicity", "aspects"), explain=False)
    reports = get_analyzer().analyze_many([i["text"] for i in items], opts)
    out = []
    for item, r in zip(items, reports):
        out.append({**item, "label": r["sentiment"]["label"], "confidence": r["sentiment"]["confidence"],
                    "score": r["sentiment"]["score"], "probabilities": r["sentiment"]["probabilities"],
                    "emotion": r["emotion"]["dominant"], "emotions": r["emotion"]["detected"][:3],
                    "is_ironic": r["irony"]["is_ironic"], "is_toxic": r["toxicity"]["is_toxic"],
                    "aspects": [{"term": a["term"], "label": a["label"]} for a in r["aspects"]]})
        observe_prediction(r["sentiment"]["label"], req.source)
    summary = aggregate.summarize(reports, dates=[i["created_at"] for i in items], topics=len(items) >= 20)
    return {"source": req.source, "query": req.query, "items": out, "summary": summary}
