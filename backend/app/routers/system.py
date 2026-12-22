from __future__ import annotations

import json
import platform

import torch
from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.config import get_settings
from app.services.analyzer import get_analyzer
from app.services.registry import get_registry
from app.telemetry import digest

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health() -> dict:
    reg = get_registry()
    s = get_settings()
    return {
        "status": "ok",
        "version": s.version,
        "device": str(reg.device),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "models_loaded": [k for k in reg.specs if reg.is_loaded(k)],
        "models_total": len(reg.specs),
        "stacker": get_analyzer().stacker is not None,
    }


@router.get("/models")
def models() -> list[dict]:
    return get_registry().describe()


@router.post("/warmup", status_code=202)
def warmup(background: BackgroundTasks) -> dict:
    """Load every model in the background (the first request otherwise pays the load cost)."""
    background.add_task(get_registry().preload)
    return {"status": "loading"}


@router.get("/benchmark")
def benchmark() -> dict:
    path = get_settings().artifacts_dir / "benchmark.json"
    if not path.exists():
        raise HTTPException(404, "No benchmark yet - run `python -m ml.collect_predictions && python -m ml.train_stacker`")
    return json.loads(path.read_text())


@router.get("/metrics")
def metrics() -> dict:
    return digest()
