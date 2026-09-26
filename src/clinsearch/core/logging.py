"""Structured logging configuration for ClinSearch.

Provides scoped console and JSON formatters with structured context,
exception serialization, and idempotent handler setup.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from clinsearch.core.config import Settings, get_settings


class JSONFormatter(logging.Formatter):
    """Formats log records as structured, single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified record as a JSON string."""
        log_payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Extract structured context passed via extra={"context": {...}}
        context = getattr(record, "context", None)
        if isinstance(context, dict):
            log_payload["context"] = context

        # Serialize exception information if present
        if record.exc_info:
            log_payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_payload, default=str)


class ConsoleFormatter(logging.Formatter):
    """Formats log records as readable text for terminal development."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified record for console output."""
        base_msg = (
            f"[{self.formatTime(record, '%Y-%m-%d %H:%M:%S')}] "
            f"[{record.levelname}] "
            f"[{record.name}]: "
            f"{record.getMessage()}"
        )

        context = getattr(record, "context", None)
        if isinstance(context, dict) and context:
            base_msg += f" | context={context}"

        if record.exc_info:
            base_msg += f"\n{self.formatException(record.exc_info)}"

        return base_msg


def setup_logging(settings: Settings | None = None) -> None:
    """Configure application logging idempotently according to settings.

    Clears existing handlers to prevent duplicate log emissions upon repeated calls.
    """
    if settings is None:
        settings = get_settings()

    root_logger = logging.getLogger()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    root_logger.setLevel(level)

    # Remove existing handlers to maintain idempotency
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)

    if settings.log_format == "json":
        formatter: logging.Formatter = JSONFormatter()
    else:
        formatter = ConsoleFormatter()

    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)
