from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import BACKEND_DIR, get_settings
from app.db import BatchJob, get_session
from app.schemas import BatchTextsRequest, JobStatus
from app.services import jobs
from app.services.analyzer import Options

router = APIRouter(prefix="/api/batch", tags=["batch"])
SAMPLE = BACKEND_DIR / "sample_data" / "example_sample.csv"


def read_table(raw: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".json":
            return pd.DataFrame(json.loads(raw))
        if suffix == ".txt":
            lines = [ln.strip() for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
            return pd.DataFrame({"text": lines})
        sep = "\t" if suffix == ".tsv" else None  # None = sniff the delimiter
        for enc in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), sep=sep, engine="python", encoding=enc)
            except UnicodeDecodeError:
                continue
    except Exception as exc:
        raise HTTPException(400, f"Could not parse file: {exc}") from exc
    raise HTTPException(400, "Unsupported file encoding")


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """Heuristics: text = string column with longest average length; date = first parseable column."""
    text_col, best = None, 0.0
    date_col = None
    for col in df.columns:
        s = df[col].dropna().head(200)
        if s.empty:
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            avg = s.astype(str).str.len().mean()
            parsed = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
            if date_col is None and parsed.notna().mean() > 0.9 and avg < 40:
                date_col = col
            elif avg > best:
                text_col, best = col, avg
    return text_col, date_col


@router.post("/preview")
async def preview(file: UploadFile = File(...)) -> dict:
    df = read_table(await file.read(), file.filename or "upload.csv")
    text_col, date_col = guess_columns(df)
    return {"filename": file.filename, "rows": len(df), "columns": [str(c) for c in df.columns],
            "suggested_text_column": text_col, "suggested_date_column": date_col,
            "sample": json.loads(df.head(5).to_json(orient="records", force_ascii=False))}


def _create_job(session: Session, name: str, texts: list[str], dates, extra, opts: Options) -> dict:
    limit = get_settings().max_batch_rows
    if len(texts) > limit:
        raise HTTPException(413, f"Batch limited to {limit} rows (got {len(texts)}). Raise SP_MAX_BATCH_ROWS to allow more.")
    job = BatchJob(name=name, total=len(texts), options={"mode": opts.mode, "analyzers": list(opts.analyzers)})
    session.add(job)
    session.commit()
    jobs.submit(job.id, texts, dates, extra, opts)
    return {"job_id": job.id, "total": len(texts)}


@router.post("/upload", status_code=202)
async def upload(
    file: UploadFile = File(...),
    text_column: str = Form(...),
    date_column: str | None = Form(None),
    mode: str = Form("ensemble"),
    analyzers: str = Form("emotion,irony,toxicity,aspects"),
    session: Session = Depends(get_session),
) -> dict:
    df = read_table(await file.read(), file.filename or "upload.csv")
    if text_column not in df.columns:
        raise HTTPException(400, f"Column {text_column!r} not found")
    df = df[df[text_column].notna() & (df[text_column].astype(str).str.strip() != "")]
    texts = df[text_column].astype(str).str.slice(0, get_settings().max_text_chars).tolist()
    dates = df[date_column].astype(str).tolist() if date_column and date_column in df.columns else None
    extra_cols = [c for c in df.columns if c not in (text_column, date_column)][:5]
    extra = json.loads(df[extra_cols].to_json(orient="records", force_ascii=False)) if extra_cols else []
    opts = Options(mode="fast" if mode == "fast" else "ensemble",
                   analyzers=tuple(a for a in analyzers.split(",") if a), explain=False)
    return _create_job(session, file.filename or "upload", texts, dates, extra, opts)


@router.post("/texts", status_code=202)
def from_texts(req: BatchTextsRequest, session: Session = Depends(get_session)) -> dict:
    texts = [t.strip()[: get_settings().max_text_chars] for t in req.texts if t.strip()]
    opts = Options(mode=req.mode, analyzers=tuple(req.analyzers), explain=False)
    return _create_job(session, req.name, texts, None, [], opts)


@router.get("/sample")
def sample_file() -> FileResponse:
    return FileResponse(SAMPLE, filename="example_sample.csv", media_type="text/csv")


@router.get("", response_model=list[JobStatus])
def list_jobs(session: Session = Depends(get_session)):
    return session.scalars(select(BatchJob).order_by(BatchJob.created_at.desc()).limit(50)).all()


def _get(session: Session, job_id: str) -> BatchJob:
    job = session.get(BatchJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@router.get("/{job_id}", response_model=JobStatus)
def status(job_id: str, session: Session = Depends(get_session)):
    return _get(session, job_id)


@router.get("/{job_id}/results")
def results(job_id: str, session: Session = Depends(get_session)) -> dict:
    job = _get(session, job_id)
    if job.status != "completed":
        raise HTTPException(409, f"Job is {job.status}")
    return {"job": JobStatus.model_validate(job, from_attributes=True).model_dump(mode="json"),
            "summary": job.summary, "rows": job.rows}


@router.get("/{job_id}/export")
def export(job_id: str, session: Session = Depends(get_session)) -> StreamingResponse:
    job = _get(session, job_id)
    if job.status != "completed":
        raise HTTPException(409, f"Job is {job.status}")
    flat = []
    for r in job.rows or []:
        flat.append({
            "text": r["text"], "sentiment": r["label"], "confidence": r["confidence"], "polarity": r["score"],
            "p_negative": r["probabilities"]["negative"], "p_neutral": r["probabilities"]["neutral"],
            "p_positive": r["probabilities"]["positive"], "emotion": r.get("emotion"),
            "ironic": r.get("is_ironic"), "toxic": r.get("is_toxic"), "topic": r.get("topic"),
            "aspects": "; ".join(f"{a['term']}:{a['label']}" for a in r.get("aspects", [])), "date": r.get("date"),
            **(r.get("meta") or {}),
        })
    buf = io.StringIO()
    pd.DataFrame(flat).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="socialpulse_{job_id}.csv"'})


@router.delete("/{job_id}", status_code=204)
def delete(job_id: str, session: Session = Depends(get_session)) -> None:
    session.delete(_get(session, job_id))
    session.commit()
