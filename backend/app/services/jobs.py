"""Background batch jobs.

A 2,000-row CSV takes minutes on CPU, far longer than an HTTP request
should stay open. Instead the API returns a ``job_id`` straight away
(``202 Accepted``) and a single worker thread does the processing. The worker
writes progress to the database, and the frontend polls ``GET
/api/batch/{id}``. This is the asynchronous request-reply pattern. In
production the worker would be a Celery/RQ/Arq process reading from a queue,
but the API contract stays the same.
"""
from __future__ import annotations

import logging
import traceback
from concurrent.futures import ThreadPoolExecutor

from app.db import BatchJob, SessionLocal, utcnow
from app.services import aggregate
from app.services.analyzer import Options, get_analyzer
from app.telemetry import observe_prediction

log = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch")
CHUNK = 32


def submit(job_id: str, texts: list[str], dates: list[str | None] | None, extra: list[dict], opts: Options) -> None:
    _executor.submit(_run, job_id, texts, dates, extra, opts)


def _update(job_id: str, **fields) -> None:
    with SessionLocal() as s:
        job = s.get(BatchJob, job_id)
        for k, v in fields.items():
            setattr(job, k, v)
        s.commit()


def _run(job_id: str, texts: list[str], dates: list[str | None] | None, extra: list[dict], opts: Options) -> None:
    try:
        _update(job_id, status="running")
        analyzer = get_analyzer()
        reports: list[dict] = []
        for i in range(0, len(texts), CHUNK):
            reports.extend(analyzer.analyze_many(texts[i:i + CHUNK], opts))
            _update(job_id, processed=len(reports))
        summary = aggregate.summarize(reports, dates=dates)
        for label, n in summary["counts"].items():
            observe_prediction(label, "batch", n)
        rows = []
        for i, r in enumerate(reports):
            row = {
                "index": i,
                "text": r["text"],
                "label": r["sentiment"]["label"],
                "confidence": r["sentiment"]["confidence"],
                "score": r["sentiment"]["score"],
                "probabilities": r["sentiment"]["probabilities"],
                "emotion": r.get("emotion", {}).get("dominant"),
                "is_ironic": r.get("irony", {}).get("is_ironic"),
                "is_toxic": r.get("toxicity", {}).get("is_toxic"),
                "aspects": [{"term": a["term"], "category": a["category"], "label": a["label"]} for a in r.get("aspects", [])],
                "date": dates[i] if dates else None,
                **({"meta": extra[i]} if extra else {}),
            }
            rows.append(row)
        topics = summary.get("topics")
        if topics:
            for p, row in zip(topics["points"], rows):
                row["topic"] = p["topic"]
        _update(job_id, status="completed", summary=summary, rows=rows, finished_at=utcnow())
    except Exception as exc:  # surface the failure to the client instead of hanging at "running"
        log.error("Batch job %s failed: %s", job_id, traceback.format_exc())
        _update(job_id, status="failed", error=str(exc), finished_at=utcnow())
