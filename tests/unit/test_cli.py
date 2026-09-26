"""Unit tests for ClinSearch command-line interface."""

import pytest

from clinsearch import __version__
from clinsearch.cli import main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify cli version subcommand outputs version number and exits cleanly."""
    exit_code = main(["version"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert f"ClinSearch version {__version__}" in captured.out


def test_cli_info(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify cli info subcommand displays app metadata and biomedical safety notice."""
    exit_code = main(["info"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Biomedical Research Platform" in captured.out
    assert "NOTICE: ClinSearch is an information retrieval & research-support" in captured.out


def test_cli_config_check(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify cli config-check validates configuration."""
    exit_code = main(["config-check"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Configuration validation: SUCCESS" in captured.out
    assert "Log Level:  INFO" in captured.out


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify cli without subcommands prints help message."""
    exit_code = main([])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "usage: clinsearch" in captured.out
    assert "Available subcommands" in captured.out
