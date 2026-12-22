"""Request / response models. Pydantic validates every incoming payload and
FastAPI turns these classes into the OpenAPI schema shown at ``/docs``."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import get_settings

AnalyzerName = Literal["emotion", "irony", "toxicity", "aspects"]
ALL: list[AnalyzerName] = ["emotion", "irony", "toxicity", "aspects"]


class AnalyzeOptionsIn(BaseModel):
    mode: Literal["ensemble", "fast"] = "ensemble"
    analyzers: list[AnalyzerName] = Field(default_factory=lambda: list(ALL))
    explain: bool = True
    custom_aspects: list[str] = Field(default_factory=list, max_length=10)


class AnalyzeRequest(AnalyzeOptionsIn):
    text: str = Field(..., min_length=1, examples=[
        "I love the new app design, but the battery drain since the update is unacceptable! @support #fail"])
    save: bool = True

    @field_validator("text")
    @classmethod
    def _limit(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        limit = get_settings().max_text_chars
        if len(v) > limit:
            raise ValueError(f"text longer than {limit} characters")
        return v


class BatchTextsRequest(AnalyzeOptionsIn):
    name: str = "Pasted texts"
    texts: list[str] = Field(..., min_length=1)
    explain: bool = False


class SourceRequest(BaseModel):
    source: Literal["bluesky", "hackernews", "reddit"]
    query: str = Field(..., min_length=1, max_length=100, examples=["iphone"])
    limit: int = Field(30, ge=5, le=100)
    mode: Literal["ensemble", "fast"] = "fast"


class HistoryItem(BaseModel):
    id: str
    created_at: datetime
    source: str
    text: str
    label: str
    confidence: float
    score: float
    dominant_emotion: str | None


class JobStatus(BaseModel):
    id: str
    name: str
    status: str
    total: int
    processed: int
    error: str | None
    created_at: datetime
    finished_at: datetime | None
