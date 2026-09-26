"""Unit tests for NCBI / PubMed ESearch client, configuration, and rate limiting."""

import logging

import httpx
import pytest
from pydantic import ValidationError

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
)
from clinsearch.data.pubmed.rate_limiter import RateLimiter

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
        PubMedConfig()  # type: ignore[call-arg]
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
