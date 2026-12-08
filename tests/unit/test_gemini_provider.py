"""Unit tests for the Gemini API generation provider (offline, via httpx.MockTransport)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from clinsearch.core.config import Settings
from clinsearch.generation.exceptions import InferenceError, ModelLoadError
from clinsearch.generation.gemini_provider import GeminiGenerationProvider
from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.protocols import GenerationPrompt, GenerationProviderProtocol

ANSWER_JSON = (
    '{"answer_text": "It reduced hospitalization.", "claims": [{"claim_id": "C1", '
    '"text": "It reduced hospitalization.", "citations": ["E1"]}], '
    '"citations_used": ["E1"], "insufficient_evidence": false}'
)


def _prompt() -> GenerationPrompt:
    return GenerationPrompt(
        system_prompt="SYSTEM RULES",
        user_prompt="<literature_evidence>...</literature_evidence>",
        formatted_prompt="unused by Gemini",
        template_version="v1.0.0",
        prompt_fingerprint="fp12345678901234",
    )


def _provider(handler: Any) -> GeminiGenerationProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiGenerationProvider(api_key="test-key", model="gemini-test", client=client)


def test_generate_sends_system_instruction_and_parses_answer() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": ANSWER_JSON}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 40},
            },
        )

    provider = _provider(handler)
    assert isinstance(provider, GenerationProviderProtocol)
    assert provider.provider_id == "gemini"
    assert provider.model_id == provider.model_revision == "gemini-test"
    assert provider.context_limit > 0
    assert provider.tokenizer is not None

    output = provider.generate(_prompt(), GenerationConfig())

    assert seen["url"].endswith("/models/gemini-test:generateContent")
    assert seen["key"] == "test-key"
    assert seen["body"]["system_instruction"]["parts"][0]["text"] == "SYSTEM RULES"
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert seen["body"]["generationConfig"]["temperature"] == 0.0
    assert output.raw_text == ANSWER_JSON
    assert (output.prompt_tokens, output.completion_tokens) == (120, 40)
    assert output.finish_reason == "stop"


def test_http_error_raises_inference_error_without_leaking_key() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "API key not valid."}})

    with pytest.raises(InferenceError, match="HTTP 400: API key not valid") as exc_info:
        _provider(handler).generate(_prompt(), GenerationConfig())
    assert "test-key" not in str(exc_info.value)


def test_non_json_error_body() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream unavailable")

    with pytest.raises(InferenceError, match="upstream unavailable"):
        _provider(handler).generate(_prompt(), GenerationConfig())


def test_blocked_prompt_without_candidates() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    with pytest.raises(InferenceError, match="SAFETY"):
        _provider(handler).generate(_prompt(), GenerationConfig())


def test_network_failure_raises_inference_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    with pytest.raises(InferenceError, match="ConnectError"):
        _provider(handler).generate(_prompt(), GenerationConfig())


def test_missing_key_rejected() -> None:
    with pytest.raises(ModelLoadError):
        GeminiGenerationProvider(api_key="")


def test_settings_read_gemini_key_from_standard_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "abc123")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "abc123"
    assert "abc123" not in repr(settings)
