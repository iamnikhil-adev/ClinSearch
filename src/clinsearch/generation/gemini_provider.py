"""Generation provider backed by the Google Gemini API (REST, via httpx).

Used for real-mode answers when a Gemini API key is configured. A hosted model answers in
seconds, versus minutes for the local Qwen model on a CPU-only host. The question and the
retrieved evidence passages are sent to Google's API.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from clinsearch.generation.exceptions import InferenceError, ModelLoadError
from clinsearch.generation.mock_provider import MockTokenizer
from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.protocols import GenerationOutput, GenerationPrompt

DEFAULT_GEMINI_MODEL: str = "gemini-3.8-flash"
GEMINI_API_BASE: str = "https://generativelanguage.googleapis.com/v1beta"
# Prompt budgeting uses a conservative character-based estimate; real Gemini context windows
# are far larger, so this only guards against pathological prompts.
_GEMINI_CONTEXT_BUDGET: int = 128_000


class GeminiGenerationProvider:
    """GenerationProviderProtocol implementation calling Gemini's generateContent endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_s: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ModelLoadError("A Gemini API key is required for the Gemini provider.")
        self._api_key = api_key
        self._model = model
        self._client = client or httpx.Client(timeout=timeout_s)
        self._tokenizer = MockTokenizer()

    @property
    def provider_id(self) -> str:
        return "gemini"

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def model_revision(self) -> str:
        # Hosted models have no pinned commit; the model name is the version identifier.
        return self._model

    @property
    def context_limit(self) -> int:
        return _GEMINI_CONTEXT_BUDGET

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def generate(self, prompt: GenerationPrompt, config: GenerationConfig) -> GenerationOutput:
        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": prompt.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt.user_prompt}]}],
            "generationConfig": {
                "temperature": config.temperature,
                "topP": config.top_p,
                "maxOutputTokens": config.max_new_tokens,
                "responseMimeType": "application/json",
            },
        }
        url = f"{GEMINI_API_BASE}/models/{self._model}:generateContent"
        start = time.perf_counter()
        try:
            response = self._client.post(
                url,
                json=body,
                headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
            )
        except httpx.HTTPError as exc:
            raise InferenceError(f"Gemini API request failed: {type(exc).__name__}") from exc

        if response.status_code != 200:
            raise InferenceError(
                f"Gemini API returned HTTP {response.status_code}: {_error_message(response)}"
            )

        payload = response.json()
        candidates = payload.get("candidates") or []
        if not candidates:
            reason = (payload.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise InferenceError(f"Gemini API returned no answer ({reason}).")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        raw_text = "".join(part.get("text", "") for part in parts)
        usage = payload.get("usageMetadata") or {}
        return GenerationOutput(
            raw_text=raw_text,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            finish_reason=str(candidate.get("finishReason", "STOP")).lower(),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", "unknown error"))[:300]
    except ValueError:
        return response.text[:300]
