from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db import Analysis, get_session
from app.schemas import AnalyzeRequest
from app.services.analyzer import Options, get_analyzer
from app.telemetry import observe_prediction

router = APIRouter(prefix="/api", tags=["analysis"])

EXAMPLES = [
    {"title": "Mixed product review", "text": "I love the new app design and the camera is stunning, but the battery drain since the last update is unacceptable. Support never replied either."},
    {"title": "Sarcasm", "text": "Oh great, another Monday. Just what I needed. My train is late again, fantastic service as always 🙄"},
    {"title": "Praise", "text": "Huge thanks to the team at @nimbus for fixing my account in minutes. Fast, friendly support - this is how it should be done! #customerservice"},
    {"title": "Angry complaint", "text": "Third time this week the app crashed and deleted my notes. I'm paying $15/month for THIS? Absolutely furious, cancelling today."},
    {"title": "Neutral question", "text": "Does anyone know whether the desktop version supports offline sync yet? Trying to decide before the trial ends."},
    {"title": "Multilingual", "text": "La entrega fue rapidísima y el producto es excelente, pero el precio es demasiado alto."},
]


@router.post("/analyze")
def analyze(req: AnalyzeRequest, session: Session = Depends(get_session)) -> dict:
    """Deep analysis of one text: sentiment ensemble, emotions, irony, toxicity,
    aspect-based sentiment, sentence arc, Integrated-Gradients explanation."""
    opts = Options(mode=req.mode, analyzers=tuple(req.analyzers), explain=req.explain, custom_aspects=req.custom_aspects)
    report = get_analyzer().analyze(req.text, opts)
    observe_prediction(report["sentiment"]["label"], "single")
    if req.save:
        row = Analysis(source="single", text=req.text, label=report["sentiment"]["label"],
                       confidence=report["sentiment"]["confidence"], score=report["sentiment"]["score"],
                       dominant_emotion=report.get("emotion", {}).get("dominant"), result=report)
        session.add(row)
        session.commit()
        report["id"] = row.id
    return report


@router.get("/examples")
def examples() -> list[dict]:
    return EXAMPLES
