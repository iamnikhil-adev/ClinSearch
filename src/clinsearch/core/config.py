"""Application configuration management using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support.

    All environment variables are prefixed with CLINSEARCH_ (e.g. CLINSEARCH_LOG_LEVEL).
    """

    model_config = SettingsConfigDict(
        env_prefix="CLINSEARCH_",
        populate_by_name=True,
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "testing", "production"] = Field(
        default="development",
        description="Application runtime environment.",
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode for verbose troubleshooting.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Application logging level threshold.",
    )
    log_format: Literal["console", "json"] = Field(
        default="console",
        description="Log output format: human-readable console or structured JSON.",
    )
    app_name: str = Field(
        default="ClinSearch",
        description="Public display name of the application.",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Base data directory.",
    )
    corpus_dir: Path = Field(
        default=Path("data/corpus"),
        description="Canonical document corpus directory.",
    )
    index_dir: Path = Field(
        default=Path("data/indexes"),
        description="Persistent search index directory.",
    )
    default_index_id: str = Field(
        default="demo_v1",
        description="Default search index identifier.",
    )
    generation_mode: Literal["real", "mock"] = Field(
        default="real",
        description="Default RAG generation execution mode.",
    )
    device: Literal["auto", "cpu", "cuda"] = Field(
        default="auto",
        description="Execution device for neural models.",
    )
    server_host: str = Field(
        default="127.0.0.1",
        description="FastAPI server bind host.",
    )
    server_port: int = Field(
        default=8000,
        description="FastAPI server bind port.",
        validation_alias=AliasChoices("PORT", "CLINSEARCH_SERVER_PORT", "server_port"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
