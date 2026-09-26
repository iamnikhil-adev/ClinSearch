"""Pytest configuration and shared fixtures for ClinSearch test suites."""

import os
from collections.abc import Generator
from typing import Any

import pytest

from clinsearch.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Generator[None, Any]:
    """Isolate tests from ambient CLINSEARCH_ environment variables."""
    # Remove any existing CLINSEARCH_ environment variables
    for key in list(os.environ.keys()):
        if key.startswith("CLINSEARCH_"):
            monkeypatch.delenv(key, raising=False)

    # Clear cached settings before and after test
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sample_settings() -> Settings:
    """Provide a default Settings instance for tests."""
    return Settings()
