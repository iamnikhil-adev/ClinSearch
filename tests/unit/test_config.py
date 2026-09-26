"""Unit tests for ClinSearch configuration management."""

import pytest
from pydantic import ValidationError

from clinsearch.core.config import Settings, get_settings


def test_default_settings() -> None:
    """Verify default configuration values."""
    settings = Settings()
    assert settings.env == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.log_format == "console"
    assert settings.app_name == "ClinSearch"


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify environment variables correctly override default settings."""
    monkeypatch.setenv("CLINSEARCH_ENV", "production")
    monkeypatch.setenv("CLINSEARCH_DEBUG", "true")
    monkeypatch.setenv("CLINSEARCH_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("CLINSEARCH_LOG_FORMAT", "json")
    monkeypatch.setenv("CLINSEARCH_APP_NAME", "CustomClinSearch")

    settings = Settings()
    assert settings.env == "production"
    assert settings.debug is True
    assert settings.log_level == "WARNING"
    assert settings.log_format == "json"
    assert settings.app_name == "CustomClinSearch"


def test_settings_invalid_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid environment value raises a validation error."""
    monkeypatch.setenv("CLINSEARCH_ENV", "invalid_environment")
    with pytest.raises(ValidationError):
        Settings()


def test_settings_invalid_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid log level raises a validation error."""
    monkeypatch.setenv("CLINSEARCH_LOG_LEVEL", "TRACE")
    with pytest.raises(ValidationError):
        Settings()


def test_get_settings_caching() -> None:
    """Verify get_settings returns a cached singleton instance."""
    settings_a = get_settings()
    settings_b = get_settings()
    assert settings_a is settings_b
