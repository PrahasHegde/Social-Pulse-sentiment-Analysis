from __future__ import annotations

from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import Analysis, get_session
from app.schemas import HistoryItem

router = APIRouter(prefix="/api/history", tags=["history"])


@router.get("", response_model=dict)
def list_history(
    q: str | None = None,
    label: str | None = Query(None, pattern="^(positive|neutral|negative)$"),
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
):
    stmt = select(Analysis)
    if q:
        stmt = stmt.where(Analysis.text.ilike(f"%{q}%"))  # bound parameter, so not SQL-injectable
    if label:
        stmt = stmt.where(Analysis.label == label)
    total = session.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = session.scalars(stmt.order_by(Analysis.created_at.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": [HistoryItem.model_validate(r, from_attributes=True).model_dump(mode="json") for r in rows]}


@router.get("/stats")
def stats(session: Session = Depends(get_session)) -> dict:
    counts = dict(session.execute(select(Analysis.label, func.count()).group_by(Analysis.label)).all())
    daily: dict[str, dict[str, int]] = defaultdict(lambda: {"positive": 0, "neutral": 0, "negative": 0})
    day = func.date(Analysis.created_at)
    for d, lbl, n in session.execute(select(day, Analysis.label, func.count()).group_by(day, Analysis.label).order_by(day)):
        daily[str(d)][lbl] = n
    emotions = session.execute(
        select(Analysis.dominant_emotion, func.count()).where(Analysis.dominant_emotion.is_not(None))
        .group_by(Analysis.dominant_emotion).order_by(func.count().desc()).limit(8)).all()
    avg_score = session.scalar(select(func.avg(Analysis.score)))
    return {"counts": counts, "total": sum(counts.values()), "avg_score": round(avg_score or 0, 4),
            "daily": [{"date": d, **v} for d, v in sorted(daily.items())],
            "emotions": [{"label": e, "count": n} for e, n in emotions]}


@router.get("/{item_id}")
def get_item(item_id: str, session: Session = Depends(get_session)) -> dict:
    row = session.get(Analysis, item_id)
    if not row:
        raise HTTPException(404, "Not found")
    return {**row.result, "id": row.id, "created_at": row.created_at.isoformat()}


@router.delete("/{item_id}", status_code=204)
def delete_item(item_id: str, session: Session = Depends(get_session)) -> None:
    row = session.get(Analysis, item_id)
    if not row:
        raise HTTPException(404, "Not found")
    session.delete(row)
    session.commit()
