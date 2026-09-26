"""Application configuration management using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with environment variable support.

    All environment variables are prefixed with CLINSEARCH_ (e.g. CLINSEARCH_LOG_LEVEL).
    """

    model_config = SettingsConfigDict(
        env_prefix="CLINSEARCH_",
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
