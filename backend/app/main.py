"""FastAPI application factory.

Run in development:   uvicorn app.main:app --reload        (from backend/)
Interactive docs:     http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import BACKEND_DIR, get_settings
from app.db import init_db
from app.routers import analyze, batch, history, sources, system
from app.services.registry import get_registry
from app.telemetry import observe_request

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Startup: create tables and optionally load every model up front.
    init_db()
    if settings.preload_models:
        get_registry().preload()
    yield
    # Shutdown: nothing to clean up. Models are freed with the process.


app = FastAPI(
    title=f"{settings.app_name} API",
    version=settings.version,
    description="Multi-model social media intelligence: stacked sentiment ensemble, emotions, irony, toxicity, "
                "aspect-based sentiment, explainability, topic discovery, batch jobs and live sources.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    # Use the route *template* (/api/batch/{job_id}) so metrics are not split per id.
    path = getattr(route, "path", "unmatched")
    observe_request(request.method, path, response.status_code, time.perf_counter() - start)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


for r in (analyze.router, batch.router, sources.router, history.router, system.router):
    app.include_router(r)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health", include_in_schema=False)
def health() -> dict:
    return {"status": "ok"}


# In production the built React app (frontend/dist) is served by FastAPI itself,
# so the whole product ships as one container on one port.
DIST = Path(BACKEND_DIR.parent / "frontend" / "dist")
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):  # unknown API route: real 404, not the HTML shell
            raise HTTPException(404, "Not found")
        candidate = DIST / full_path
        if full_path and candidate.is_file() and DIST in candidate.resolve().parents:
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")  # client-side routing fallback
