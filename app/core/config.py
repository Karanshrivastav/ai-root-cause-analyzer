"""
app/core/config.py
------------------
Centralized application configuration using pydantic-settings.
All values are loaded from environment variables / .env file.
"""

from functools import lru_cache
from typing import Optional
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application-wide settings.
    Values are read from environment variables (case-insensitive).
    A .env file in the project root is automatically loaded.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_env: str = Field(default="development", description="Runtime environment")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    app_log_level: str = Field(default="INFO")
    app_secret_key: str = Field(default="dev-secret-key-change-in-production")
    app_name: str = "AI Root Cause Analyzer"
    app_version: str = "1.0.0"

    # ── OpenAI ───────────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o")
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    openai_max_tokens: int = Field(default=2048)
    openai_temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    # ── Elasticsearch ────────────────────────────────────────────────────────
    elasticsearch_url: str = Field(default="http://localhost:9200")
    elasticsearch_username: Optional[str] = Field(default="elastic")
    elasticsearch_password: Optional[str] = Field(default="changeme")
    elasticsearch_index: str = Field(default="logs-*")
    elasticsearch_verify_certs: bool = Field(default=False)

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./data/chroma_db")
    chroma_collection_name: str = Field(default="incidents")

    # ── RAG ──────────────────────────────────────────────────────────────────
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    # ── Log Processing ───────────────────────────────────────────────────────
    log_max_lines: int = Field(default=500, ge=10, le=5000)
    log_lookback_minutes: int = Field(default=60, ge=1)

    # ── Anomaly Detection ────────────────────────────────────────────────────
    anomaly_zscore_threshold: float = Field(default=3.0)
    anomaly_cpu_threshold: float = Field(default=90.0)
    anomaly_memory_threshold: float = Field(default=85.0)
    anomaly_error_rate_threshold: float = Field(default=5.0)

    # ── Dashboard ────────────────────────────────────────────────────────────
    streamlit_port: int = Field(default=8501)
    api_base_url: str = Field(default="http://localhost:8000")

    @field_validator("app_log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def is_development(self) -> bool:
        return self.app_env.lower() == "development"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Returns cached application settings.
    Use this instead of instantiating Settings directly.
    """
    return Settings()