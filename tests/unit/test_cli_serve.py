"""Unit tests for clinsearch serve CLI command and reload environment propagation."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clinsearch.cli import create_parser, main
from clinsearch.core.config import get_settings


@pytest.fixture(autouse=True)
def clean_env():
    """Ensure environment variables are restored after each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)
    get_settings.cache_clear()


def test_serve_cli_parser_defaults():
    """Verify serve parser defaults match Settings defaults."""
    parser = create_parser()
    args = parser.parse_args(["serve"])

    assert args.command == "serve"
    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.reload is False
    assert args.mode is None
    assert args.index_id == "demo_v1"
    assert args.index_dir == "data/indexes" or "data\\indexes" in args.index_dir


def test_serve_cli_parser_custom_args():
    """Verify serve parser parses explicit custom options."""
    parser = create_parser()
    args = parser.parse_args(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--reload",
            "--mode",
            "mock",
            "--index-id",
            "custom_idx",
            "--index-dir",
            "/custom/indexes",
        ]
    )

    assert args.host == "0.0.0.0"
    assert args.port == 9000
    assert args.reload is True
    assert args.mode == "mock"
    assert args.index_id == "custom_idx"
    assert args.index_dir == "/custom/indexes"


def test_serve_reload_false_execution():
    """Verify serve with reload=False creates app instance and passes to uvicorn.run."""
    mock_app = MagicMock()
    with (
        patch("clinsearch.api.app.create_app", return_value=mock_app) as mock_create_app,
        patch("uvicorn.run") as mock_uvicorn_run,
    ):
        code = main(
            [
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8080",
                "--index-id",
                "test_idx",
                "--mode",
                "mock",
            ]
        )

        assert code == 0
        mock_create_app.assert_called_once_with(
            index_id="test_idx",
            index_dir=Path("data/indexes"),
            generation_mode="mock",
        )
        mock_uvicorn_run.assert_called_once_with(
            mock_app,
            host="127.0.0.1",
            port=8080,
        )


def test_serve_reload_true_execution_and_env_propagation():
    """Verify serve with reload=True propagates CLI parameters into environment."""
    with patch("uvicorn.run") as mock_uvicorn_run:
        code = main(
            [
                "serve",
                "--reload",
                "--host",
                "0.0.0.0",
                "--port",
                "8088",
                "--index-id",
                "reload_idx",
                "--index-dir",
                "custom/dir",
                "--mode",
                "mock",
            ]
        )

        assert code == 0

        # Verify environment variable propagation
        assert os.environ["CLINSEARCH_DEFAULT_INDEX_ID"] == "reload_idx"
        assert os.environ["CLINSEARCH_INDEX_DIR"] == str(Path("custom/dir"))
        assert os.environ["CLINSEARCH_GENERATION_MODE"] == "mock"
        assert os.environ["CLINSEARCH_SERVER_HOST"] == "0.0.0.0"
        assert os.environ["CLINSEARCH_SERVER_PORT"] == "8088"

        # Verify uvicorn.run received import string factory
        mock_uvicorn_run.assert_called_once_with(
            "clinsearch.api.app:create_app",
            host="0.0.0.0",
            port=8088,
            reload=True,
            factory=True,
        )


def test_serve_reload_omitted_flags_fallback():
    """Verify reload mode with omitted flags falls back to Settings defaults."""
    with patch("uvicorn.run") as mock_uvicorn_run:
        code = main(["serve", "--reload"])

        assert code == 0
        assert os.environ["CLINSEARCH_DEFAULT_INDEX_ID"] == "demo_v1"
        assert os.environ["CLINSEARCH_SERVER_HOST"] == "127.0.0.1"
        assert os.environ["CLINSEARCH_SERVER_PORT"] == "8000"

        mock_uvicorn_run.assert_called_once_with(
            "clinsearch.api.app:create_app",
            host="127.0.0.1",
            port=8000,
            reload=True,
            factory=True,
        )


def test_serve_cli_parser_resolves_port_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify serve CLI parser defaults reflect Render PORT environment variable."""
    monkeypatch.setenv("PORT", "10000")
    get_settings.cache_clear()
    parser = create_parser()

    # Omitted --port uses PORT from environment
    args = parser.parse_args(["serve", "--host", "0.0.0.0"])
    assert args.port == 10000
    assert args.host == "0.0.0.0"

    # Explicit --port flag overrides environment
    explicit_args = parser.parse_args(["serve", "--port", "8080"])
    assert explicit_args.port == 8080


def test_serve_execution_with_render_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clinsearch serve binds to 0.0.0.0 and PORT when executed in container mode."""
    monkeypatch.setenv("PORT", "10000")
    get_settings.cache_clear()

    mock_app = MagicMock()
    with (
        patch("clinsearch.api.app.create_app", return_value=mock_app),
        patch("uvicorn.run") as mock_uvicorn_run,
    ):
        code = main(["serve", "--host", "0.0.0.0"])
        assert code == 0
        mock_uvicorn_run.assert_called_once_with(
            mock_app,
            host="0.0.0.0",
            port=10000,
        )
