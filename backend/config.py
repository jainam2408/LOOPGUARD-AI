"""Application configuration and structured logging for LoopGuard AI."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LoopGuard AI"
    app_env: str = "development"
    log_level: str = "INFO"

    # Database (SQLite default for zero-config local execution; PostgreSQL supported via DATABASE_URL)
    database_url: str = f"sqlite:///{BASE_DIR / 'backend' / 'data' / 'loopguard.db'}"

    # LLM configuration
    llm_provider: str = "auto"  # auto | gemini | openai_compatible | ollama | local_grounded
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"

    # RAG configuration
    chroma_persist_dir: str = str(BASE_DIR / "backend" / "data" / "chroma_db")
    knowledge_sources_dir: str = str(BASE_DIR / "knowledge_base" / "sources")
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True

    # ML Artifacts
    saved_models_dir: str = str(BASE_DIR / "ml" / "saved_models")

    # Isolated Sandbox Execution
    enable_sandbox_execution: bool = True
    sandbox_timeout_seconds: float = 3.0
    sandbox_memory_mb: int = 128


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    Path(BASE_DIR / "backend" / "data").mkdir(parents=True, exist_ok=True)
    Path(settings.saved_models_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    return settings


def configure_logging(level: str | None = None) -> logging.Logger:
    settings = get_settings()
    log_level = (level or settings.log_level).upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("loopguard")
