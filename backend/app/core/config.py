"""
backend/app/core/config.py
Centralized settings using Pydantic BaseSettings.
Reads from environment variables / .env file automatically.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache
import os


class Settings(BaseSettings):
    # ── App ───────────────────────────────────────────────────────────────────
    APP_NAME:        str  = "Fake News Detection API"
    APP_VERSION:     str  = "1.0.0"
    DEBUG:           bool = False
    API_V1_PREFIX:   str  = "/api/v1"

    # ── Security ──────────────────────────────────────────────────────────────
    SECRET_KEY:      str  = "change-this-in-production-32-chars-min"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL:    str  = "postgresql://fakenews:fakenews@localhost:5432/fakenews_db"

    # ── External APIs ─────────────────────────────────────────────────────────
    GOOGLE_FACT_CHECK_API_KEY: str = ""

    # ── ML Models ─────────────────────────────────────────────────────────────
    MODELS_DIR:      str  = os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "models")
    BERT_MODEL_DIR:  str  = os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "models", "bert_finetuned")

    # ── CORS ──────────────────────────────────────────────────────────────────
    ALLOWED_ORIGINS: list = ["http://localhost:3000", "http://localhost:5173"]

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW:   int = 60   # seconds

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """
    Cached settings singleton.
    @lru_cache ensures .env is read only once, not on every request.
    """
    return Settings()
