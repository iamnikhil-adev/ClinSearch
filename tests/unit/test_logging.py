"""Unit tests for ClinSearch structured logging."""

import json
import logging

from clinsearch.core.config import Settings
from clinsearch.core.logging import ConsoleFormatter, JSONFormatter, setup_logging


def test_json_formatter_basic() -> None:
    """Verify JSONFormatter generates valid JSON with standard fields."""
    formatter = JSONFormatter()
    record = logging.LogRecord(
        name="clinsearch.test",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="Test message %s",
        args=("arg1",),
        exc_info=None,
    )

    output = formatter.format(record)
    parsed = json.loads(output)

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "clinsearch.test"
    assert parsed["message"] == "Test message arg1"
    assert "timestamp" in parsed
    assert "context" not in parsed
    assert "exception" not in parsed


def test_json_formatter_with_context() -> None:
    """Verify JSONFormatter includes structured context when provided."""
    formatter = JSONFormatter()
    record = logging.LogRecord(
        name="clinsearch.test",
        level=logging.INFO,
        pathname="test.py",
        lineno=10,
        msg="Contextual event",
        args=(),
        exc_info=None,
    )
    record.context = {"doc_id": "PMC12345", "score": 0.95}

    output = formatter.format(record)
    parsed = json.loads(output)

    assert parsed["context"] == {"doc_id": "PMC12345", "score": 0.95}


def test_json_formatter_with_exception() -> None:
    """Verify JSONFormatter serializes exception traceback when exc_info is present."""
    formatter = JSONFormatter()
    try:
        raise ValueError("Simulated failure")
    except ValueError:
        import sys

        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="clinsearch.test",
        level=logging.ERROR,
        pathname="test.py",
        lineno=10,
        msg="Error occurred",
        args=(),
        exc_info=exc_info,
    )

    output = formatter.format(record)
    parsed = json.loads(output)

    assert parsed["level"] == "ERROR"
    assert "exception" in parsed
    assert "ValueError: Simulated failure" in parsed["exception"]


def test_console_formatter_basic() -> None:
    """Verify ConsoleFormatter generates readable string format."""
    formatter = ConsoleFormatter()
    record = logging.LogRecord(
        name="clinsearch.test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=10,
        msg="Warning event",
        args=(),
        exc_info=None,
    )
    record.context = {"user": "analyst"}

    output = formatter.format(record)
    assert "[WARNING]" in output
    assert "[clinsearch.test]" in output
    assert "Warning event" in output
    assert "context={'user': 'analyst'}" in output


def test_setup_logging_idempotency_and_handlers() -> None:
    """Verify setup_logging does not produce duplicate handlers upon repeated invocations."""
    settings = Settings(log_level="DEBUG", log_format="json")

    # Call setup_logging multiple times
    setup_logging(settings)
    setup_logging(settings)
    setup_logging(settings)

    root_logger = logging.getLogger()
    assert root_logger.level == logging.DEBUG
    # Exactly one stream handler should be registered
    assert len(root_logger.handlers) == 1
    assert isinstance(root_logger.handlers[0].formatter, JSONFormatter)


def test_console_formatter_with_exception() -> None:
    """Verify ConsoleFormatter appends formatted exception traceback."""
    formatter = ConsoleFormatter()
    try:
        raise RuntimeError("Console failure")
    except RuntimeError:
        import sys

        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="clinsearch.test",
        level=logging.ERROR,
        pathname="test.py",
        lineno=25,
        msg="Critical event",
        args=(),
        exc_info=exc_info,
    )

    output = formatter.format(record)
    assert "[ERROR]" in output
    assert "Critical event" in output
    assert "RuntimeError: Console failure" in output


def test_setup_logging_default_console() -> None:
    """Verify setup_logging defaults to console formatter when called without arguments."""
    setup_logging()

    root_logger = logging.getLogger()
    assert len(root_logger.handlers) == 1
    assert isinstance(root_logger.handlers[0].formatter, ConsoleFormatter)
