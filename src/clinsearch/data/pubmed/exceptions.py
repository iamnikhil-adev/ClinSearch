"""Exception hierarchy and secret sanitization for PubMed client.

All exceptions sanitize secret-bearing strings (such as API keys) to prevent
credential leakage in tracebacks, logs, and user-facing messages.
"""

import logging
import re
from typing import Any

_API_KEY_PATTERN = re.compile(r"(api_key=)[^&\s\"'\)\>]+", re.IGNORECASE)


def sanitize_secrets(text: str) -> str:
    """Mask sensitive parameter values such as api_key in URLs and text."""
    return _API_KEY_PATTERN.sub(r"\1***", text)


class SecretScrubbingFilter(logging.Filter):
    """Logging filter that scrubs sensitive query parameters such as api_key."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize secrets in log message and arguments."""
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: sanitize_secrets(str(v))
                    if isinstance(v, str) or "URL" in type(v).__name__
                    else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, (list, tuple)):
                cleaned: list[Any] = []
                for arg in record.args:
                    if isinstance(arg, str) or "URL" in type(arg).__name__:
                        cleaned.append(sanitize_secrets(str(arg)))
                    else:
                        cleaned.append(arg)
                record.args = tuple(cleaned)
        if isinstance(record.msg, str):
            record.msg = sanitize_secrets(record.msg)
        return True


class PubMedError(Exception):
    """Base exception for all PubMed / NCBI E-utilities operations."""

    def __init__(self, message: str) -> None:
        super().__init__(sanitize_secrets(message))


class PubMedConfigurationError(PubMedError):
    """Raised when PubMed client configuration is invalid or violates constraints."""


class PubMedRequestError(PubMedError):
    """Raised when a request cannot be initiated or fails at the transport layer."""


class PubMedTimeoutError(PubMedRequestError):
    """Raised when an HTTP request times out after exhausting all retry attempts."""


class PubMedHTTPError(PubMedRequestError):
    """Raised when NCBI E-utilities returns an unsuccessful HTTP status code."""

    def __init__(
        self,
        message: str,
        status_code: int,
        response_body: str | None = None,
    ) -> None:
        sanitized_msg = sanitize_secrets(message)
        super().__init__(f"HTTP {status_code}: {sanitized_msg}")
        self.status_code = status_code
        self.response_body = sanitize_secrets(response_body) if response_body else None


class PubMedRateLimitError(PubMedHTTPError):
    """Raised when NCBI rate limits are exceeded (HTTP 429) after retries exhausted."""

    def __init__(
        self,
        message: str,
        status_code: int = 429,
        retry_after: float | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message=message, status_code=status_code, response_body=response_body)
        self.retry_after = retry_after


class PubMedServerError(PubMedHTTPError):
    """Raised when NCBI returns a 5xx server error after exhausting all retries."""


class PubMedAPIError(PubMedError):
    """Raised when NCBI returns an explicit logical error payload (e.g. ERROR field)."""

    def __init__(self, message: str, ncbi_error: str | None = None) -> None:
        super().__init__(message)
        self.ncbi_error = sanitize_secrets(ncbi_error) if ncbi_error else None


class PubMedResponseError(PubMedError):
    """Raised when NCBI response body cannot be decoded or lacks expected structure."""


class PubMedParseError(PubMedError):
    """Raised when XML parsing of a PubMed document or set fails."""


class PubMedRecordParseError(PubMedParseError):
    """Raised when parsing or validating an individual PubMed record fails.

    Contains the record's PMID (if known) and a concise, safe failure reason.
    Does not dump raw XML payloads.
    """

    def __init__(self, reason: str, pmid: str | None = None) -> None:
        self.reason = reason
        self.pmid = pmid
        prefix = f"Record PMID {pmid}: " if pmid else "Record: "
        super().__init__(f"{prefix}{reason}")


class PubMedPipelineError(PubMedError):
    """Raised when an unrecoverable failure occurs during pipeline ingestion."""
