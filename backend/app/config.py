"""Application settings.

Every value can be overridden with an environment variable prefixed with
``SP_`` (e.g. ``SP_DEVICE=cuda``) or through a ``.env`` file in ``backend/``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SP_", env_file=BACKEND_DIR / ".env", extra="ignore")

    app_name: str = "Social Pulse"
    version: str = "4.0.0"

    # --- Hugging Face model ids (or local folders) ---------------------------
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    bertweet_sentiment_model: str = "finiteautomata/bertweet-base-sentiment-analysis"
    multilingual_sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    emotion_model: str = "SamLowe/roberta-base-go_emotions"
    irony_model: str = "cardiffnlp/twitter-roberta-base-irony"
    toxicity_model: str = "unitary/toxic-bert"
    absa_model: str = "yangheng/deberta-v3-base-absa-v1.1"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Ensemble ---------------------------------------------------------
    # auto = follow artifacts/ensemble.json written by ml/train_stacker.py; or force "mean" / "stacker"
    ensemble_strategy: str = "auto"

    # --- Runtime ------------------------------------------------------------
    device: str = "auto"  # auto | cpu | cuda | mps
    torch_threads: int = 0  # 0 = let torch decide
    batch_size: int = 32
    max_tokens: int = 256  # per chunk fed to a classifier
    preload_models: bool = False  # load every model at startup instead of lazily
    quantize: bool = False  # dynamic int8 quantisation of Linear layers (CPU only)

    # --- Limits -------------------------------------------------------------
    max_text_chars: int = 5000
    max_batch_rows: int = 2000
    max_source_items: int = 100

    # --- Storage ------------------------------------------------------------
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'socialpulse.db').as_posix()}"
    artifacts_dir: Path = BACKEND_DIR / "artifacts"

    # --- HTTP ---------------------------------------------------------------
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])

    # --- Optional third-party credentials -----------------------------------
    reddit_client_id: str | None = None
    reddit_client_secret: str | None = None
    reddit_user_agent: str = "SocialPulse/4.0 (sentiment research)"


@lru_cache
def get_settings() -> Settings:
    return Settings()
