"""PubMed client for interacting with NCBI E-utilities ESearch endpoint.

Provides synchronous search capabilities with process-local rate limiting,
exponential backoff, secret scrubbing, and structured diagnostic parsing.
"""

import logging
import random
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

import httpx

from clinsearch.data.pubmed.config import PUBMED_DATABASE, PubMedConfig
from clinsearch.data.pubmed.exceptions import (
    PubMedAPIError,
    PubMedHTTPError,
    PubMedRateLimitError,
    PubMedRequestError,
    PubMedResponseError,
    PubMedServerError,
    PubMedTimeoutError,
    SecretScrubbingFilter,
    sanitize_secrets,
)
from clinsearch.data.pubmed.models import (
    ESearchErrorList,
    ESearchWarningList,
    PubMedSearchResult,
)
from clinsearch.data.pubmed.rate_limiter import RateLimiter

_logger = logging.getLogger(__name__)


class PubMedClient:
    """Client for querying the NCBI E-utilities ESearch endpoint.

    Manages connection lifecycle, process-local rate limiting, retry logic
    with bounded exponential backoff, and robust parsing of search responses
    and query diagnostics.
    """

    def __init__(
        self,
        config: PubMedConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng_fn: Callable[[], float] = random.random,
    ) -> None:
        self._config = config
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._rng_fn = rng_fn
        self._rate_limiter = RateLimiter(
            requests_per_second=config.effective_requests_per_second,
            time_fn=time_fn,
            sleep_fn=sleep_fn,
        )
        self._client = httpx.Client(
            base_url=config.base_url.rstrip("/"),
            timeout=httpx.Timeout(config.timeout_seconds),
            transport=transport,
        )

        # Attach secret scrubber to httpx logger to prevent query param leakage
        httpx_logger = logging.getLogger("httpx")
        if not any(isinstance(f, SecretScrubbingFilter) for f in httpx_logger.filters):
            httpx_logger.addFilter(SecretScrubbingFilter())

    @property
    def config(self) -> PubMedConfig:
        """Return the configuration associated with this client."""
        return self._config

    @property
    def rate_limiter(self) -> RateLimiter:
        """Return the internal rate limiter instance."""
        return self._rate_limiter

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client session."""
        self._client.close()

    def _compute_backoff(self, attempt: int) -> float:
        """Calculate exponential backoff delay with jitter bounded by max_backoff_seconds."""
        base_delay = float(self._config.backoff_factor * (2**attempt))
        jitter = float(self._rng_fn() * 0.5 * base_delay)
        total = base_delay + jitter
        return float(min(total, self._config.max_backoff_seconds))

    def search(
        self,
        query: str,
        *,
        retmax: int = 20,
        retstart: int = 0,
        usehistory: bool = False,
    ) -> PubMedSearchResult:
        """Execute a search query against NCBI ESearch and return typed results.

        Parameters
        ----------
        query : str
            Biomedical search terms or query string.
        retmax : int, default 20
            Maximum number of PMIDs to return (between 1 and 10000).
        retstart : int, default 0
            Sequential index of the first record to retrieve (non-negative).
        usehistory : bool, default False
            Whether to store search results on NCBI history server for session caching.

        Returns
        -------
        PubMedSearchResult
            Parsed search result containing total count, retrieved PMIDs,
            history identifiers, and search diagnostics.

        Raises
        ------
        PubMedRequestError
            If input arguments are invalid or network communication fails.
        PubMedTimeoutError
            If requests time out and all retries are exhausted.
        PubMedRateLimitError
            If HTTP 429 is encountered and all retries are exhausted.
        PubMedServerError
            If HTTP 5xx is encountered and all retries are exhausted.
        PubMedHTTPError
            If a non-retryable 4xx client error is returned.
        PubMedAPIError
            If NCBI returns an explicit logical error payload.
        PubMedResponseError
            If NCBI response body is not valid JSON or lacks required schema.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise PubMedRequestError("Search query must not be empty or whitespace.")

        if retmax < 1 or retmax > 10000:
            raise PubMedRequestError(f"retmax must be between 1 and 10000, got {retmax}.")

        if retstart < 0:
            raise PubMedRequestError(f"retstart must be non-negative, got {retstart}.")

        params: dict[str, str] = {
            "db": PUBMED_DATABASE,
            "term": cleaned_query,
            "retmode": "json",
            "retmax": str(retmax),
            "retstart": str(retstart),
            "usehistory": "y" if usehistory else "n",
            "tool": self._config.tool,
            "email": self._config.email,
        }
        if self._config.api_key is not None:
            secret_val = self._config.api_key.get_secret_value().strip()
            if secret_val:
                params["api_key"] = secret_val

        start_time = self._time_fn()
        max_attempts = 1 + self._config.max_retries

        for attempt in range(max_attempts):
            self._rate_limiter.acquire()
            try:
                response = self._client.get("/esearch.fcgi", params=params)
            except httpx.TimeoutException as exc:
                if attempt < self._config.max_retries:
                    delay = self._compute_backoff(attempt)
                    _logger.warning(
                        "PubMed search request timed out, retrying",
                        extra={"context": {"attempt": attempt + 1, "delay_seconds": delay}},
                    )
                    self._sleep_fn(delay)
                    continue
                raise PubMedTimeoutError(
                    f"Search request timed out after {attempt + 1} attempts."
                ) from exc
            except httpx.NetworkError as exc:
                if attempt < self._config.max_retries:
                    delay = self._compute_backoff(attempt)
                    _logger.warning(
                        "PubMed search network error, retrying",
                        extra={"context": {"attempt": attempt + 1, "delay_seconds": delay}},
                    )
                    self._sleep_fn(delay)
                    continue
                raise PubMedRequestError(
                    f"Search network request failed after {attempt + 1} attempts."
                ) from exc
            except httpx.HTTPError as exc:
                raise PubMedRequestError(
                    f"HTTP client error: {sanitize_secrets(str(exc))}"
                ) from exc

            # Handle HTTP 200 OK
            if response.status_code == 200:
                return self._parse_success_response(
                    response=response,
                    query_length=len(cleaned_query),
                    retmax=retmax,
                    retstart=retstart,
                    attempt=attempt + 1,
                    start_time=start_time,
                )

            # Handle HTTP 429 Rate Limit
            if response.status_code == 429:
                retry_after_str = response.headers.get("Retry-After")
                retry_after: float | None = None
                if retry_after_str:
                    try:
                        retry_after = float(retry_after_str)
                    except ValueError:
                        retry_after = None

                if attempt < self._config.max_retries:
                    delay = (
                        retry_after if retry_after is not None else self._compute_backoff(attempt)
                    )
                    _logger.warning(
                        "PubMed search rate limit (429) encountered, retrying",
                        extra={
                            "context": {
                                "attempt": attempt + 1,
                                "delay_seconds": delay,
                                "retry_after": retry_after,
                            }
                        },
                    )
                    self._sleep_fn(delay)
                    continue
                raise PubMedRateLimitError(
                    f"Rate limit exceeded (HTTP 429) after {attempt + 1} attempts.",
                    status_code=429,
                    retry_after=retry_after,
                    response_body=response.text,
                )

            # Handle HTTP 5xx Server Errors
            if response.status_code in (500, 502, 503, 504):
                if attempt < self._config.max_retries:
                    delay = self._compute_backoff(attempt)
                    _logger.warning(
                        f"PubMed search received server error ({response.status_code}), retrying",
                        extra={
                            "context": {
                                "attempt": attempt + 1,
                                "status_code": response.status_code,
                                "delay_seconds": delay,
                            }
                        },
                    )
                    self._sleep_fn(delay)
                    continue
                msg = (
                    f"NCBI server error (HTTP {response.status_code}) after {attempt + 1} attempts."
                )
                raise PubMedServerError(
                    msg,
                    status_code=response.status_code,
                    response_body=response.text,
                )

            # Handle permanent 4xx or unexpected status codes (no retry)
            msg = f"NCBI request failed with status {response.status_code}"
            if response.text:
                msg += f": {response.text.strip()}"
            raise PubMedHTTPError(
                msg,
                status_code=response.status_code,
                response_body=response.text,
            )

        raise PubMedRequestError("Unexpected loop termination in search.")

    def _parse_success_response(
        self,
        response: httpx.Response,
        query_length: int,
        retmax: int,
        retstart: int,
        attempt: int,
        start_time: float,
    ) -> PubMedSearchResult:
        """Parse and validate a successful HTTP 200 NCBI ESearch JSON payload."""
        try:
            payload: Any = response.json()
        except Exception as exc:
            raise PubMedResponseError(
                f"Failed to parse NCBI ESearch response as JSON: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise PubMedResponseError(
                "Malformed NCBI ESearch response: root element is not a JSON object."
            )

        # Check for top-level logical errors
        if "error" in payload:
            raise PubMedAPIError(
                f"NCBI ESearch API error: {payload['error']}",
                ncbi_error=str(payload["error"]),
            )
        if "ERROR" in payload:
            raise PubMedAPIError(
                f"NCBI ESearch API error: {payload['ERROR']}",
                ncbi_error=str(payload["ERROR"]),
            )

        esearch_res = payload.get("esearchresult")
        if esearch_res is None:
            raise PubMedResponseError(
                "Malformed NCBI ESearch response: missing 'esearchresult' key."
            )

        if not isinstance(esearch_res, dict):
            raise PubMedResponseError(
                "Malformed NCBI ESearch response: 'esearchresult' is not a JSON object."
            )

        # Check for esearchresult logical errors
        if "ERROR" in esearch_res:
            raise PubMedAPIError(
                f"NCBI ESearch logical error: {esearch_res['ERROR']}",
                ncbi_error=str(esearch_res["ERROR"]),
            )
        if "error" in esearch_res:
            raise PubMedAPIError(
                f"NCBI ESearch logical error: {esearch_res['error']}",
                ncbi_error=str(esearch_res["error"]),
            )

        # Extract counts and offsets
        try:
            count = int(esearch_res.get("count", 0))
            res_retmax = int(esearch_res.get("retmax", 0))
            res_retstart = int(esearch_res.get("retstart", 0))
        except (ValueError, TypeError) as exc:
            raise PubMedResponseError(
                f"Invalid numeric pagination field in esearchresult: {exc}"
            ) from exc

        id_list = tuple(str(x) for x in esearch_res.get("idlist", []))
        webenv = esearch_res.get("webenv")
        query_key = esearch_res.get("querykey") or esearch_res.get("query_key")
        query_translation = esearch_res.get("querytranslation")

        # Parse diagnostics without raising
        raw_errorlist = esearch_res.get("errorlist") or {}
        error_list = ESearchErrorList(
            phrases_not_found=raw_errorlist.get("phrasesnotfound", ()),
            fields_not_found=raw_errorlist.get("fieldsnotfound", ()),
        )

        raw_warninglist = esearch_res.get("warninglist") or {}
        warning_list = ESearchWarningList(
            phrases_ignored=raw_warninglist.get("phrasesignored", ()),
            quoted_phrases_not_found=raw_warninglist.get("quotedphrasesnotfound", ()),
            output_messages=raw_warninglist.get("outputmessages", ()),
        )

        result = PubMedSearchResult(
            count=count,
            retmax=res_retmax,
            retstart=res_retstart,
            id_list=id_list,
            webenv=webenv,
            query_key=query_key,
            query_translation=query_translation,
            error_list=error_list,
            warning_list=warning_list,
        )

        duration_ms = (self._time_fn() - start_time) * 1000.0
        _logger.info(
            "PubMed search executed successfully",
            extra={
                "context": {
                    "operation": "esearch",
                    "query_length": query_length,
                    "retmax": retmax,
                    "retstart": retstart,
                    "attempt": attempt,
                    "duration_ms": round(duration_ms, 2),
                    "result_count": len(result.id_list),
                    "total_count": result.count,
                }
            },
        )
        return result
