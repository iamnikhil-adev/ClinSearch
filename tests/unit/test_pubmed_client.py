"""Unit tests for NCBI / PubMed ESearch client, configuration, and rate limiting."""

import logging
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from clinsearch.data.pubmed.batch import (
    DEFAULT_BATCH_SIZE,
    MAX_BATCH_SIZE,
    chunk_pmids,
    normalize_pmid,
)
from clinsearch.data.pubmed.client import PubMedClient
from clinsearch.data.pubmed.config import (
    NCBI_AUTHENTICATED_RPS_CEILING,
    NCBI_UNAUTHENTICATED_RPS_CEILING,
    PUBMED_DATABASE,
    PubMedConfig,
)
from clinsearch.data.pubmed.exceptions import (
    PubMedAPIError,
    PubMedHTTPError,
    PubMedRateLimitError,
    PubMedRequestError,
    PubMedResponseError,
    PubMedServerError,
    PubMedTimeoutError,
    sanitize_secrets,
)
from clinsearch.data.pubmed.models import (
    ESearchErrorList,
    ESearchWarningList,
    PubMedSearchResult,
    RawPubMedResponse,
)
from clinsearch.data.pubmed.rate_limiter import RateLimiter
from clinsearch.data.pubmed.raw_store import RawPubMedStore

# ---------------------------------------------------------------------------
# Test Fixtures & Deterministic Clock Helpers
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic, simulated clock for rate limiter and retry testing."""

    def __init__(self, initial_time: float = 100.0) -> None:
        self.current_time = initial_time
        self.sleep_calls: list[float] = []

    def now(self) -> float:
        return self.current_time

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.current_time += seconds


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def valid_config() -> PubMedConfig:
    return PubMedConfig(
        email="developer@example.org",
        tool="test-clinsearch",
    )


# ---------------------------------------------------------------------------
# 1. Configuration & Ceiling Tests
# ---------------------------------------------------------------------------


def test_missing_email_raises_validation_error() -> None:
    with pytest.raises(ValidationError) as exc_info:
        PubMedConfig(_env_file=None)  # type: ignore[call-arg]
    assert "email" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_email",
    [
        "",
        "   ",
        "invalid",
        "invalid@no-tld",
        "space in@example.com",
        "@example.com",
        "developer@",
        "dev@.com",
    ],
)
def test_malformed_email_rejected(bad_email: str) -> None:
    with pytest.raises(ValidationError):
        PubMedConfig(email=bad_email)


def test_default_rate_limit_without_api_key() -> None:
    cfg = PubMedConfig(email="dev@example.org")
    assert cfg.effective_requests_per_second == NCBI_UNAUTHENTICATED_RPS_CEILING
    assert cfg.effective_requests_per_second == 3.0


def test_default_rate_limit_with_api_key() -> None:
    cfg = PubMedConfig(email="dev@example.org", api_key="secret-key-123")  # type: ignore[arg-type]
    assert cfg.effective_requests_per_second == NCBI_AUTHENTICATED_RPS_CEILING
    assert cfg.effective_requests_per_second == 10.0


def test_explicit_rate_limit_override_lower_than_ceiling() -> None:
    # Unauthenticated: ceiling 3.0, override 1.5 is valid
    cfg_unauth = PubMedConfig(email="dev@example.org", requests_per_second=1.5)
    assert cfg_unauth.effective_requests_per_second == 1.5

    # Authenticated: ceiling 10.0, override 5.0 is valid
    cfg_auth = PubMedConfig(
        email="dev@example.org",
        api_key="secret-key-123",  # type: ignore[arg-type]
        requests_per_second=5.0,
    )
    assert cfg_auth.effective_requests_per_second == 5.0


def test_override_above_unauthenticated_ceiling_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        PubMedConfig(email="dev@example.org", requests_per_second=3.5)
    assert "exceeds NCBI supported ceiling (3.0 RPS) without API key" in str(exc_info.value)


def test_override_above_authenticated_ceiling_rejected() -> None:
    with pytest.raises(ValidationError) as exc_info:
        PubMedConfig(
            email="dev@example.org",
            api_key="secret-key-123",  # type: ignore[arg-type]
            requests_per_second=12.0,
        )
    assert "exceeds NCBI supported ceiling (10.0 RPS) with API key" in str(exc_info.value)


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0])
def test_invalid_timeout_rejected(bad_timeout: float) -> None:
    with pytest.raises(ValidationError):
        PubMedConfig(email="dev@example.org", timeout_seconds=bad_timeout)


def test_negative_max_retries_rejected() -> None:
    with pytest.raises(ValidationError):
        PubMedConfig(email="dev@example.org", max_retries=-1)


def test_invalid_backoff_values_rejected() -> None:
    # backoff_factor must be > 0
    with pytest.raises(ValidationError):
        PubMedConfig(email="dev@example.org", backoff_factor=0)

    # max_backoff must be >= backoff_factor
    with pytest.raises(ValidationError):
        PubMedConfig(
            email="dev@example.org",
            backoff_factor=5.0,
            max_backoff_seconds=2.0,
        )


def test_pubmed_database_constant() -> None:
    assert PUBMED_DATABASE == "pubmed"


# ---------------------------------------------------------------------------
# 2. Query Validation Tests
# ---------------------------------------------------------------------------


def test_empty_query_raises_request_error(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="Search query must not be empty"):
        client.search("")


def test_whitespace_query_raises_request_error(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="Search query must not be empty"):
        client.search("   \n\t  ")


@pytest.mark.parametrize("invalid_retmax", [0, -1, 10001])
def test_invalid_retmax_raises_request_error(
    valid_config: PubMedConfig, invalid_retmax: int
) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="retmax must be between 1 and 10000"):
        client.search("cancer", retmax=invalid_retmax)


def test_negative_retstart_raises_request_error(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="retstart must be non-negative"):
        client.search("cancer", retstart=-1)


# ---------------------------------------------------------------------------
# 3. Successful ESearch Responses & Model Parsing
# ---------------------------------------------------------------------------


def test_successful_search_parsing(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["db"] == "pubmed"
        assert request.url.params["term"] == "immunotherapy"
        assert request.url.params["retmode"] == "json"
        assert request.url.params["retmax"] == "2"
        assert request.url.params["retstart"] == "0"
        assert request.url.params["usehistory"] == "n"
        assert request.url.params["tool"] == "test-clinsearch"
        assert request.url.params["email"] == "developer@example.org"

        data = {
            "header": {"type": "esearch", "version": "0.3"},
            "esearchresult": {
                "count": "42",
                "retmax": "2",
                "retstart": "0",
                "idlist": ["12345", "67890"],
                "querytranslation": "immunotherapy[All Fields]",
            },
        }
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    result = client.search("immunotherapy", retmax=2)

    assert isinstance(result, PubMedSearchResult)
    assert result.count == 42
    assert result.retmax == 2
    assert result.retstart == 0
    assert result.id_list == ("12345", "67890")
    assert result.query_translation == "immunotherapy[All Fields]"
    assert result.webenv is None
    assert result.query_key is None
    assert result.error_list.phrases_not_found == ()
    assert result.warning_list.output_messages == ()


def test_empty_search_result_count_zero(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        data = {
            "esearchresult": {
                "count": "0",
                "retmax": "20",
                "retstart": "0",
                "idlist": [],
            }
        }
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    result = client.search("nonexistent_disease_xyz_123")

    assert result.count == 0
    assert result.id_list == ()
    assert result.retmax == 20
    assert result.retstart == 0


def test_history_server_session_keys(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["usehistory"] == "y"
        data = {
            "esearchresult": {
                "count": "100",
                "retmax": "5",
                "retstart": "0",
                "idlist": ["1", "2", "3", "4", "5"],
                "webenv": "NCID_1_TEST_WEBENV_KEY",
                "querykey": "1",
            }
        }
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    result = client.search("cardiology", retmax=5, usehistory=True)

    assert result.webenv == "NCID_1_TEST_WEBENV_KEY"
    assert result.query_key == "1"
    assert len(result.id_list) == 5


# ---------------------------------------------------------------------------
# 4. Diagnostics Preservation (errorlist & warninglist)
# ---------------------------------------------------------------------------


def test_errorlist_and_warninglist_preserved_without_raising(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        data = {
            "esearchresult": {
                "count": "1",
                "retmax": "1",
                "retstart": "0",
                "idlist": ["99999"],
                "errorlist": {
                    "phrasesnotfound": ["unknown_phrase"],
                    "fieldsnotfound": ["bad_field"],
                },
                "warninglist": {
                    "phrasesignored": ["and", "the"],
                    "quotedphrasesnotfound": ['"exact phrase missing"'],
                    "outputmessages": ["Notice: search term simplified"],
                },
            }
        }
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    result = client.search("unknown_phrase [bad_field] AND the")

    assert result.count == 1
    assert result.id_list == ("99999",)
    assert isinstance(result.error_list, ESearchErrorList)
    assert isinstance(result.warning_list, ESearchWarningList)
    assert result.error_list.phrases_not_found == ("unknown_phrase",)
    assert result.error_list.fields_not_found == ("bad_field",)
    assert result.warning_list.phrases_ignored == ("and", "the")
    assert result.warning_list.quoted_phrases_not_found == ('"exact phrase missing"',)
    assert result.warning_list.output_messages == ("Notice: search term simplified",)


# ---------------------------------------------------------------------------
# 5. Logical & Protocol Error Handling
# ---------------------------------------------------------------------------


def test_ncbi_logical_error_payload_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"esearchresult": {"ERROR": "Query syntax error or term failure"}},
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedAPIError) as exc_info:
        client.search("syntax_error[[")
    assert "Query syntax error" in str(exc_info.value)
    assert exc_info.value.ncbi_error == "Query syntax error or term failure"


def test_top_level_error_payload_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Database is unavailable"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedAPIError) as exc_info:
        client.search("cancer")
    assert "Database is unavailable" in str(exc_info.value)


def test_malformed_non_json_response_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html><body>Gateway Error</body></html>")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedResponseError, match="Failed to parse NCBI ESearch response as JSON"):
        client.search("cancer")


def test_missing_esearchresult_key_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"header": {"type": "esearch"}})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedResponseError, match="missing 'esearchresult' key"):
        client.search("cancer")


# ---------------------------------------------------------------------------
# 6. HTTP Status Errors & Permanent 4xx No-Retry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_permanent_4xx_does_not_retry(
    fake_clock: FakeClock, valid_config: PubMedConfig, status_code: int
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(status_code, text=f"Client Error {status_code}")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedHTTPError) as exc_info:
        client.search("diabetes")

    assert exc_info.value.status_code == status_code
    assert call_count == 1  # Exactly 1 attempt, no retries
    assert len(fake_clock.sleep_calls) == 0


# ---------------------------------------------------------------------------
# 7. Retry Engine: 429, 5xx, Timeouts, and Network Errors
# ---------------------------------------------------------------------------


def test_retry_on_503_then_success(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(503, text="Service Temporarily Unavailable")
        return httpx.Response(
            200,
            json={
                "esearchresult": {
                    "count": "1",
                    "retmax": "1",
                    "retstart": "0",
                    "idlist": ["101"],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,  # Zero jitter for deterministic assertion
    )

    result = client.search("hypertension")

    assert call_count == 2
    assert result.id_list == ("101",)
    assert len(fake_clock.sleep_calls) == 1
    # backoff_factor 0.5 * 2^0 = 0.5s
    assert fake_clock.sleep_calls[0] == pytest.approx(0.5)


def test_retry_exhaustion_on_persistent_500(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedServerError) as exc_info:
        client.search("cancer")

    # 1 initial attempt + 3 retries = 4 calls total
    assert call_count == 4
    assert exc_info.value.status_code == 500
    assert len(fake_clock.sleep_calls) == 3


def test_rate_limit_429_with_retry_after(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429, headers={"Retry-After": "2.5"}, text="Rate limit exceeded")
        return httpx.Response(
            200,
            json={
                "esearchresult": {
                    "count": "1",
                    "retmax": "1",
                    "retstart": "0",
                    "idlist": ["202"],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    result = client.search("oncology")

    assert call_count == 2
    assert result.id_list == ("202",)
    assert len(fake_clock.sleep_calls) == 1
    assert fake_clock.sleep_calls[0] == 2.5


def test_rate_limit_429_exhaustion(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, headers={"Retry-After": "1.0"}, text="Rate limit exceeded")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedRateLimitError) as exc_info:
        client.search("asthma")

    assert call_count == 4
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 1.0


def test_timeout_retry_then_success(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ReadTimeout("Socket read timed out")
        return httpx.Response(
            200,
            json={
                "esearchresult": {
                    "count": "1",
                    "retmax": "1",
                    "retstart": "0",
                    "idlist": ["303"],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    result = client.search("genomics")

    assert call_count == 2
    assert result.id_list == ("303",)
    assert len(fake_clock.sleep_calls) == 1


def test_timeout_exhaustion_raises_timeout_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("Socket read timed out")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedTimeoutError) as exc_info:
        client.search("genomics")

    assert call_count == 4
    assert "Search request timed out after 4 attempts" in str(exc_info.value)


def test_network_error_exhaustion_raises_request_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ConnectError("Failed to resolve host")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedRequestError) as exc_info:
        client.search("genomics")

    assert call_count == 4
    assert "Search network request failed after 4 attempts" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 8. Rate Limiter Interval & Determinism
# ---------------------------------------------------------------------------


def test_rate_limiter_interval_enforcement(fake_clock: FakeClock) -> None:
    limiter = RateLimiter(
        requests_per_second=2.0,  # 0.5s interval
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    assert limiter.interval == 0.5

    # First request: immediate, no sleep
    limiter.acquire()
    assert len(fake_clock.sleep_calls) == 0

    # Second request immediately after (clock has not advanced): must sleep 0.5s
    limiter.acquire()
    assert len(fake_clock.sleep_calls) == 1
    assert fake_clock.sleep_calls[0] == pytest.approx(0.5)

    # Third request 0.2s after second: must sleep remainder 0.3s
    fake_clock.current_time += 0.2
    limiter.acquire()
    assert len(fake_clock.sleep_calls) == 2
    assert fake_clock.sleep_calls[1] == pytest.approx(0.3)


def test_rate_limiter_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        RateLimiter(0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        RateLimiter(-2.0)


# ---------------------------------------------------------------------------
# 9. Secret Safety (API Key Scrubbing)
# ---------------------------------------------------------------------------


def test_api_key_scrubbed_from_sanitizer() -> None:
    raw_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?term=cancer&api_key=SECRET_KEY_XYZ&tool=app"
    sanitized = sanitize_secrets(raw_url)
    assert "SECRET_KEY_XYZ" not in sanitized
    assert "api_key=***" in sanitized


def test_api_key_never_leaks_in_http_exception(fake_clock: FakeClock) -> None:
    cfg = PubMedConfig(
        email="dev@example.org",
        api_key="SUPER_SECRET_NCBI_TOKEN_999",  # type: ignore[arg-type]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        # Confirm api_key is passed over the wire
        assert request.url.params["api_key"] == "SUPER_SECRET_NCBI_TOKEN_999"
        return httpx.Response(403, text="Forbidden: invalid api_key=SUPER_SECRET_NCBI_TOKEN_999")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        cfg,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedHTTPError) as exc_info:
        client.search("cancer")

    exc_str = str(exc_info.value)
    exc_repr = repr(exc_info.value)
    body_str = exc_info.value.response_body or ""

    assert "SUPER_SECRET_NCBI_TOKEN_999" not in exc_str
    assert "SUPER_SECRET_NCBI_TOKEN_999" not in exc_repr
    assert "SUPER_SECRET_NCBI_TOKEN_999" not in body_str
    assert "api_key=***" in exc_str or "Forbidden" in exc_str


def test_api_key_never_leaks_in_logs(
    fake_clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    cfg = PubMedConfig(
        email="dev@example.org",
        api_key="MY_SECRET_KEY_777",  # type: ignore[arg-type]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        data = {
            "esearchresult": {
                "count": "5",
                "retmax": "5",
                "retstart": "0",
                "idlist": ["1", "2"],
            }
        }
        return httpx.Response(200, json=data)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        cfg,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    client.search("cardiac")

    for record in caplog.records:
        formatted = record.getMessage()
        assert "MY_SECRET_KEY_777" not in formatted
        if hasattr(record, "context"):
            context_str = str(record.context)
            assert "MY_SECRET_KEY_777" not in context_str


# ---------------------------------------------------------------------------
# 10. Context Manager Lifecycle
# ---------------------------------------------------------------------------


def test_client_context_manager_closes_session(valid_config: PubMedConfig) -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"esearchresult": {"count": "0"}})
    )
    with PubMedClient(valid_config, transport=transport) as client:
        assert not client._client.is_closed
        assert client.config == valid_config
        assert client.rate_limiter is not None
    assert client._client.is_closed


# ---------------------------------------------------------------------------
# 11. Model Coercion & Parser Edge Cases
# ---------------------------------------------------------------------------


def test_models_coerce_scalar_and_none() -> None:
    err = ESearchErrorList(
        phrases_not_found="single_term",  # type: ignore[arg-type]
        fields_not_found=None,  # type: ignore[arg-type]
    )
    assert err.phrases_not_found == ("single_term",)
    assert err.fields_not_found == ()

    warn = ESearchWarningList(
        phrases_ignored="ignored_term",  # type: ignore[arg-type]
        quoted_phrases_not_found=None,  # type: ignore[arg-type]
        output_messages="msg",  # type: ignore[arg-type]
    )
    assert warn.phrases_ignored == ("ignored_term",)
    assert warn.quoted_phrases_not_found == ()
    assert warn.output_messages == ("msg",)

    res = PubMedSearchResult(
        count=1,
        retmax=1,
        retstart=0,
        id_list="single_pmid",  # type: ignore[arg-type]
    )
    assert res.id_list == ("single_pmid",)

    res_none = PubMedSearchResult(
        count=0,
        retmax=0,
        retstart=0,
        id_list=None,  # type: ignore[arg-type]
    )
    assert res_none.id_list == ()


def test_response_root_not_dict_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=["unexpected", "list"]))
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    with pytest.raises(PubMedResponseError, match="root element is not a JSON object"):
        client.search("cancer")


def test_esearchresult_not_dict_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"esearchresult": "not-an-object"})
    )
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    with pytest.raises(PubMedResponseError, match="'esearchresult' is not a JSON object"):
        client.search("cancer")


def test_esearchresult_lowercase_error_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"esearchresult": {"error": "Invalid syntax"}})
    )
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    with pytest.raises(PubMedAPIError, match="NCBI ESearch logical error: Invalid syntax"):
        client.search("cancer")


def test_top_level_uppercase_error_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"ERROR": "Fatal system problem"})
    )
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    with pytest.raises(PubMedAPIError, match="NCBI ESearch API error: Fatal system problem"):
        client.search("cancer")


def test_invalid_numeric_field_in_esearchresult_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"esearchresult": {"count": "not-a-number"}})
    )
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )
    with pytest.raises(PubMedResponseError, match="Invalid numeric pagination field"):
        client.search("cancer")


def test_rate_limit_invalid_retry_after_header_falls_back_to_backoff(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429, headers={"Retry-After": "invalid-str"}, text="Rate limit")
        return httpx.Response(
            200,
            json={"esearchresult": {"count": "1", "retmax": "1", "retstart": "0", "idlist": ["1"]}},
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    result = client.search("cancer")
    assert result.count == 1
    assert call_count == 2
    assert fake_clock.sleep_calls[0] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 12. M1.3: PMID Normalization & Batch Chunking
# ---------------------------------------------------------------------------


def test_normalize_pmid_valid() -> None:
    assert normalize_pmid("12345") == "12345"
    assert normalize_pmid("  67890  ") == "67890"
    assert normalize_pmid("PMID:99999") == "99999"
    assert normalize_pmid("pmid:11111") == "11111"
    assert normalize_pmid("PMID:  22222 ") == "22222"


@pytest.mark.parametrize(
    "bad_pmid",
    [
        None,
        "",
        "   ",
        "0",
        "01234",
        "-5",
        "abc",
        "PMID:",
        "123.45",
        "123 456",
    ],
)
def test_normalize_pmid_invalid(bad_pmid: object) -> None:
    with pytest.raises(ValueError):
        normalize_pmid(bad_pmid)


def test_chunk_pmids_semantics() -> None:
    assert DEFAULT_BATCH_SIZE == 200
    assert MAX_BATCH_SIZE == 500

    # Empty input
    assert chunk_pmids([], batch_size=200) == []

    # Fewer than batch_size
    pmids = ["1", "2", "3"]
    batches = chunk_pmids(pmids, batch_size=10)
    assert batches == [("1", "2", "3")]

    # Exact batch_size
    pmids_20 = [str(i) for i in range(1, 21)]
    batches_20 = chunk_pmids(pmids_20, batch_size=20)
    assert len(batches_20) == 1
    assert len(batches_20[0]) == 20

    # Remainder
    pmids_25 = [str(i) for i in range(1, 26)]
    batches_25 = chunk_pmids(pmids_25, batch_size=20)
    assert len(batches_25) == 2
    assert len(batches_25[0]) == 20
    assert len(batches_25[1]) == 5
    assert batches_25[0] == tuple(str(i) for i in range(1, 21))
    assert batches_25[1] == tuple(str(i) for i in range(21, 26))

    # Duplicates are preserved at low-level chunking
    dups = ["1", "2", "1", "3", "2"]
    assert chunk_pmids(dups, batch_size=5) == [("1", "2", "1", "3", "2")]


@pytest.mark.parametrize("bad_size", [0, -1, MAX_BATCH_SIZE + 1])
def test_chunk_pmids_invalid_size(bad_size: int) -> None:
    with pytest.raises(ValueError):
        chunk_pmids(["1", "2"], batch_size=bad_size)


# ---------------------------------------------------------------------------
# 13. M1.3: EFetch Method Selection (GET vs POST)
# ---------------------------------------------------------------------------

SAMPLE_PUBMED_XML = b"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2024//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_240101.dtd">
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">42796321</PMID>
      <Article PubModel="Print-Electronic">
        <ArticleTitle>Deep learning in thoracic radiology.</ArticleTitle>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_efetch_uses_get_for_small_batch(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    method_used = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal method_used
        method_used = request.method
        assert request.method == "GET"
        assert request.url.params["db"] == "pubmed"
        assert request.url.params["retmode"] == "xml"
        assert request.url.params["id"] == "42796321,42796287"
        assert request.url.params["tool"] == "test-clinsearch"
        assert request.url.params["email"] == "developer@example.org"
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    resp = client.fetch_batch(["42796321", "42796287"])
    assert method_used == "GET"
    assert resp.raw_content == SAMPLE_PUBMED_XML
    assert resp.response_size_bytes == len(SAMPLE_PUBMED_XML)
    assert resp.requested_pmids == ("42796321", "42796287")
    assert resp.status_code == 200
    assert "Deep learning in thoracic radiology" in resp.text


def test_efetch_uses_get_for_exactly_200_pmids(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    method_used = ""
    pmids = [str(1000 + i) for i in range(200)]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal method_used
        method_used = request.method
        assert request.method == "GET"
        assert request.url.params["id"] == ",".join(pmids)
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    resp = client.fetch_batch(pmids)
    assert method_used == "GET"
    assert len(resp.requested_pmids) == 200


def test_efetch_uses_post_for_201_pmids(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    method_used = ""
    content_type_header = ""
    pmids = [str(1000 + i) for i in range(201)]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal method_used, content_type_header
        method_used = request.method
        content_type_header = request.headers.get("content-type", "")
        assert request.method == "POST"
        assert "application/x-www-form-urlencoded" in content_type_header
        # Query params in URL should be empty; data should be form-encoded in request.content
        assert "id" not in request.url.params
        body_text = request.content.decode("utf-8")
        assert "db=pubmed" in body_text
        assert "retmode=xml" in body_text
        assert "tool=test-clinsearch" in body_text
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    resp = client.fetch_batch(pmids)
    assert method_used == "POST"
    assert len(resp.requested_pmids) == 201


def test_efetch_uses_post_for_500_pmids(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    method_used = ""
    pmids = [str(1000 + i) for i in range(500)]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal method_used
        method_used = request.method
        assert request.method == "POST"
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    resp = client.fetch_batch(pmids)
    assert method_used == "POST"
    assert len(resp.requested_pmids) == 500


def test_efetch_rejects_empty_pmids(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="must not be empty"):
        client.fetch_batch([])


def test_efetch_rejects_exceeding_max_batch_size(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    oversized = [str(i) for i in range(1, MAX_BATCH_SIZE + 2)]
    with pytest.raises(PubMedRequestError, match="exceeds maximum configured limit"):
        client.fetch_batch(oversized)


# ---------------------------------------------------------------------------
# 14. M1.3: Multi-Batch Fetching, Deduplication, and Fail-Fast
# ---------------------------------------------------------------------------


def test_fetch_by_pmids_deduplication_and_multi_batch(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        ids = request.url.params["id"].split(",")
        calls.append(ids)
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    # 5 IDs with duplicates: "1", "2", "1", "3", "2", "4", "5"
    input_pmids = ["PMID:1", "2", "1", "3", "PMID:2", "4", "5"]
    # With batch_size=2 and deduplicate=True: unique IDs are ["1", "2", "3", "4", "5"]
    # Batches: ["1", "2"], ["3", "4"], ["5"] (3 batches)
    responses = client.fetch_by_pmids(input_pmids, batch_size=2, deduplicate=True)

    assert len(responses) == 3
    assert len(calls) == 3
    assert calls[0] == ["1", "2"]
    assert calls[1] == ["3", "4"]
    assert calls[2] == ["5"]
    assert responses[0].batch_index == 0
    assert responses[0].total_batches == 3
    assert responses[1].batch_index == 1
    assert responses[2].batch_index == 2


def test_fetch_by_pmids_without_deduplication(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    calls: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        ids = request.url.params["id"].split(",")
        calls.append(ids)
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    input_pmids = ["1", "1", "2"]
    responses = client.fetch_by_pmids(input_pmids, batch_size=2, deduplicate=False)

    assert len(responses) == 2
    assert calls[0] == ["1", "1"]
    assert calls[1] == ["2"]


def test_fetch_by_pmids_empty_returns_empty(valid_config: PubMedConfig) -> None:
    client = PubMedClient(valid_config)
    assert client.fetch_by_pmids([]) == []


def test_fetch_by_pmids_middle_batch_failure_fails_fast(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        # Batch 1 (attempt 1): success
        if request.url.params["id"] == "1,2":
            return httpx.Response(200, content=SAMPLE_PUBMED_XML)
        # Batch 2: persistent 500 error
        return httpx.Response(500, text="Internal Server Error")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    input_pmids = ["1", "2", "3", "4", "5", "6"]  # 3 batches of 2
    with pytest.raises(PubMedRequestError) as exc_info:
        client.fetch_by_pmids(input_pmids, batch_size=2)

    # Failure must occur on batch 2 of 3 with 2 PMIDs
    msg = str(exc_info.value)
    assert "EFetch batch 2/3 failed (2 PMIDs)" in msg
    # Batch 1 took 1 call, Batch 2 took 1 initial + 3 retries = 4 calls. Batch 3 was never called.
    assert call_count == 5


# ---------------------------------------------------------------------------
# 15. M1.3: History Server EFetch
# ---------------------------------------------------------------------------


def test_fetch_from_history_success(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.params["db"] == "pubmed"
        assert request.url.params["retmode"] == "xml"
        assert request.url.params["WebEnv"] == "NCID_1_HISTORY_KEY"
        assert request.url.params["query_key"] == "2"
        assert request.url.params["retstart"] == "10"
        assert request.url.params["retmax"] == "50"
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    resp = client.fetch_from_history(
        webenv="NCID_1_HISTORY_KEY",
        query_key="2",
        retstart=10,
        retmax=50,
    )

    assert resp.raw_content == SAMPLE_PUBMED_XML
    assert resp.webenv == "NCID_1_HISTORY_KEY"
    assert resp.query_key == "2"
    assert resp.requested_pmids == ()


@pytest.mark.parametrize(
    ("bad_webenv", "bad_key"),
    [
        ("", "1"),
        ("   ", "1"),
        ("NCID_1", ""),
        ("NCID_1", "   "),
    ],
)
def test_fetch_from_history_invalid_keys(
    valid_config: PubMedConfig, bad_webenv: str, bad_key: str
) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError):
        client.fetch_from_history(webenv=bad_webenv, query_key=bad_key)


@pytest.mark.parametrize("bad_retstart", [-1, -10])
def test_fetch_from_history_negative_retstart(
    valid_config: PubMedConfig, bad_retstart: int
) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="retstart must be non-negative"):
        client.fetch_from_history("NCID_1", "1", retstart=bad_retstart)


@pytest.mark.parametrize("bad_retmax", [0, -1, 10001])
def test_fetch_from_history_invalid_retmax(valid_config: PubMedConfig, bad_retmax: int) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="retmax must be between 1 and 10000"):
        client.fetch_from_history("NCID_1", "1", retmax=bad_retmax)


# ---------------------------------------------------------------------------
# 16. M1.3: Response Validation & Payload Verification
# ---------------------------------------------------------------------------


def test_efetch_empty_body_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"   "))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    with pytest.raises(PubMedResponseError, match="empty response body"):
        client.fetch_batch(["123"])


def test_efetch_html_document_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    html_content = b"<!DOCTYPE html><html><body>Error 503 Backend Timeout</body></html>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=html_content))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    with pytest.raises(PubMedResponseError, match="HTML"):
        client.fetch_batch(["123"])


def test_efetch_ncbi_error_xml_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    err_xml = b"<eFetchResult><ERROR>UID list empty or malformed</ERROR></eFetchResult>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=err_xml))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    with pytest.raises(PubMedAPIError, match="UID list empty or malformed"):
        client.fetch_batch(["123"])


def test_efetch_top_level_error_tag_raises_api_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    err_xml = b"<ERROR>Service is temporarily unavailable</ERROR>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=err_xml))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    with pytest.raises(PubMedAPIError, match="Service is temporarily unavailable"):
        client.fetch_batch(["123"])


def test_efetch_xml_with_word_error_in_abstract_succeeds(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    # Verify that legitimate biomedical text containing the substring "error" is NOT rejected
    xml_with_error_word = b"""<?xml version="1.0" encoding="utf-8"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation Status="MEDLINE" Owner="NLM">
          <PMID Version="1">99999999</PMID>
          <Article>
            <ArticleTitle>Diagnostic error rates in radiology interpretation</ArticleTitle>
            <Abstract><AbstractText>Standard error margin was 2.3%.</AbstractText></Abstract>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=xml_with_error_word))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    resp = client.fetch_batch(["99999999"])
    assert resp.raw_content == xml_with_error_word
    assert "Diagnostic error rates" in resp.text


def test_efetch_unexpected_root_tag_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    xml_bad_root = b"<UnexpectedDocument><Record/></UnexpectedDocument>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=xml_bad_root))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)
    with pytest.raises(PubMedResponseError, match="Unexpected XML root element"):
        client.fetch_batch(["123"])


# ---------------------------------------------------------------------------
# 17. M1.3: Content-Addressed Raw Store (RawPubMedStore)
# ---------------------------------------------------------------------------


def test_raw_pubmed_store_deterministic_and_atomic(tmp_path: Path) -> None:
    store = RawPubMedStore(tmp_path / "raw_pubmed")
    assert store.base_dir == (tmp_path / "raw_pubmed").resolve()

    content = b"<PubmedArticleSet><PMID>12345</PMID></PubmedArticleSet>"
    resp = RawPubMedResponse(
        raw_content=content,
        content_type="application/xml",
        status_code=200,
        requested_pmids=("12345",),
        response_size_bytes=len(content),
    )

    # 1. Deterministic hashing: target path depends strictly on SHA-256
    expected_hash = store.compute_hash(content)
    expected_path = store.base_dir / f"{expected_hash}.xml"
    assert store.get_target_path(content) == expected_path

    # 2. First write creates file
    saved_path = store.save(resp)
    assert saved_path == expected_path
    assert saved_path.exists()
    assert saved_path.read_bytes() == content

    # 3. Overwrite protection: raises FileExistsError if exists and overwrite=False
    with pytest.raises(FileExistsError, match="already exists"):
        store.save(resp, overwrite=False, exist_ok=False)

    # 4. Idempotency with exist_ok=True
    idempotent_path = store.save(resp, exist_ok=True)
    assert idempotent_path == saved_path

    # 5. Overwrite=True succeeds
    overwritten_path = store.save(resp, overwrite=True)
    assert overwritten_path == saved_path
    assert overwritten_path.read_bytes() == content

    # 6. Different content produces different target path
    content2 = b"<PubmedArticleSet><PMID>67890</PMID></PubmedArticleSet>"
    resp2 = RawPubMedResponse(
        raw_content=content2,
        content_type="application/xml",
        status_code=200,
        requested_pmids=("67890",),
        response_size_bytes=len(content2),
    )
    saved_path2 = store.save(resp2)
    assert saved_path2 != saved_path
    assert saved_path2.read_bytes() == content2


# ---------------------------------------------------------------------------
# 18. M1.3: EFetch Security & Secret Scrubbing
# ---------------------------------------------------------------------------


def test_efetch_secret_scrubbing_in_exception(fake_clock: FakeClock) -> None:
    cfg = PubMedConfig(
        email="dev@example.org",
        api_key="SECRET_TOKEN_EFETCH_777",  # type: ignore[arg-type]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403, text="Forbidden: api_key=SECRET_TOKEN_EFETCH_777 is not authorized"
        )

    transport = httpx.MockTransport(handler)
    client = PubMedClient(cfg, transport=transport, time_fn=fake_clock.now)

    with pytest.raises(PubMedHTTPError) as exc_info:
        client.fetch_batch(["12345"])

    exc_str = str(exc_info.value)
    assert "SECRET_TOKEN_EFETCH_777" not in exc_str
    assert "api_key=***" in exc_str


# ---------------------------------------------------------------------------
# 19. M1.3: EFetch Retries, Edge Cases & Storage Cleanup
# ---------------------------------------------------------------------------


def test_efetch_with_api_key_and_history_api_key(
    fake_clock: FakeClock,
) -> None:
    cfg = PubMedConfig(
        email="dev@example.org",
        api_key="MY_KEY_XYZ",  # type: ignore[arg-type]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == "MY_KEY_XYZ"
        return httpx.Response(200, content=SAMPLE_PUBMED_XML, headers={"Content-Type": "text/xml"})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(cfg, transport=transport, time_fn=fake_clock.now)

    resp1 = client.fetch_batch(["12345"])
    assert resp1.status_code == 200

    resp2 = client.fetch_from_history("NCID_1", "1")
    assert resp2.status_code == 200


@pytest.mark.parametrize("invalid_batch_size", [0, -1, 501])
def test_fetch_by_pmids_invalid_batch_size_rejected(
    valid_config: PubMedConfig, invalid_batch_size: int
) -> None:
    client = PubMedClient(valid_config)
    with pytest.raises(PubMedRequestError, match="must be between 1 and"):
        client.fetch_by_pmids(["123"], batch_size=invalid_batch_size)


def test_efetch_timeout_and_recovery(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ReadTimeout("Timeout")
        return httpx.Response(200, content=SAMPLE_PUBMED_XML)

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    resp = client.fetch_batch(["123"])
    assert call_count == 2
    assert resp.status_code == 200
    assert len(fake_clock.sleep_calls) == 1


def test_efetch_timeout_exhaustion(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ReadTimeout("Timeout")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedTimeoutError, match="EFetch request timed out"):
        client.fetch_batch(["123"])
    assert call_count == 4


def test_efetch_network_error_exhaustion(fake_clock: FakeClock, valid_config: PubMedConfig) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        raise httpx.ConnectError("Connection refused")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedRequestError, match="EFetch network request failed"):
        client.fetch_batch(["123"])
    assert call_count == 4


def test_efetch_rate_limit_429_exhaustion(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, headers={"Retry-After": "2.0"}, text="Rate limit")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
    )

    with pytest.raises(PubMedRateLimitError, match="Rate limit exceeded"):
        client.fetch_batch(["123"])
    assert call_count == 4


def test_efetch_server_error_503_exhaustion(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(503, text="Service Unavailable")

    transport = httpx.MockTransport(handler)
    client = PubMedClient(
        valid_config,
        transport=transport,
        time_fn=fake_clock.now,
        sleep_fn=fake_clock.sleep,
        rng_fn=lambda: 0.0,
    )

    with pytest.raises(PubMedServerError, match="NCBI server error"):
        client.fetch_batch(["123"])
    assert call_count == 4


def test_efetch_malformed_xml_not_html_raises_response_error(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    bad_xml = b"<PubmedArticleSet><MedlineCitation>unclosed"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=bad_xml))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)

    with pytest.raises(PubMedResponseError, match="Failed to parse NCBI EFetch response as XML"):
        client.fetch_batch(["123"])


def test_efetch_efetchresult_with_lowercase_error_tag(
    fake_clock: FakeClock, valid_config: PubMedConfig
) -> None:
    err_xml = b"<eFetchResult><error>ID not found in database</error></eFetchResult>"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=err_xml))
    client = PubMedClient(valid_config, transport=transport, time_fn=fake_clock.now)

    with pytest.raises(PubMedAPIError, match="ID not found in database"):
        client.fetch_batch(["123"])


def test_raw_pubmed_response_coercions() -> None:
    content = b"<xml/>"
    resp_none = RawPubMedResponse(
        raw_content=content,
        content_type="text/xml",
        response_size_bytes=len(content),
        requested_pmids=None,  # type: ignore[arg-type]
    )
    assert resp_none.requested_pmids == ()

    resp_scalar = RawPubMedResponse(
        raw_content=content,
        content_type="text/xml",
        response_size_bytes=len(content),
        requested_pmids="999",  # type: ignore[arg-type]
    )
    assert resp_scalar.requested_pmids == ("999",)


def test_raw_pubmed_store_temp_file_cleanup_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RawPubMedStore(tmp_path / "cleanup_test")
    resp = RawPubMedResponse(
        raw_content=b"<data/>",
        content_type="text/xml",
        response_size_bytes=7,
    )

    # Force an error during Path.replace to verify cleanup
    def mock_replace(_self: Path, _target: Path) -> Path:
        raise OSError("Disk write simulation failure")

    monkeypatch.setattr(Path, "replace", mock_replace)

    with pytest.raises(OSError, match="Disk write simulation failure"):
        store.save(resp)

    # Ensure no lingering temporary files remained in the directory
    temp_files = list(store.base_dir.glob("tmp_raw_pubmed_*"))
    assert len(temp_files) == 0
