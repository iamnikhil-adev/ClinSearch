"""Deterministic mock generation provider for offline unit and integration testing."""

from __future__ import annotations

from typing import Any

from clinsearch.generation.models import GenerationConfig
from clinsearch.generation.protocols import (
    GenerationOutput,
    GenerationPrompt,
    GenerationProviderProtocol,
)


class MockTokenizer:
    """Mock tokenizer providing deterministic chat formatting and token counting."""

    def __init__(self, char_per_token: int = 4) -> None:
        self.char_per_token = char_per_token

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,  # noqa: ARG002
        add_generation_prompt: bool = True,
    ) -> str:
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def encode(self, text: str) -> list[int]:
        # Return deterministic synthetic token list proportional to text length
        count = max(1, len(text) // self.char_per_token)
        return list(range(count))

    def __call__(self, text: str) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}


class MockGenerationProvider:
    """Deterministic offline generation provider implementing GenerationProviderProtocol."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        model_revision: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        context_limit: int = 32768,
        responses: list[str] | None = None,
        default_response: str | None = None,
        tokenizer: Any = None,
    ) -> None:
        self._model_id = model_id
        self._model_revision = model_revision
        self._context_limit = context_limit
        self._responses = list(responses) if responses is not None else []
        self._default_response = default_response or (
            '{\n  "answer_text": "Paxlovid significantly reduces COVID-19 hospitalization.",\n'
            '  "claims": [\n    {\n      "claim_id": "C1",\n'
            '      "text": "Paxlovid reduces hospitalization by 89% in high-risk patients.",\n'
            '      "citations": ["E1"]\n    }\n  ],\n'
            '  "citations_used": ["E1"],\n  "insufficient_evidence": false\n}'
        )
        self._tokenizer = tokenizer or MockTokenizer()
        self.call_count = 0
        self.prompts_received: list[GenerationPrompt] = []

    @property
    def provider_id(self) -> str:
        return "mock"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def context_limit(self) -> int:
        return self._context_limit

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def generate(
        self,
        prompt: GenerationPrompt,
        config: GenerationConfig,  # noqa: ARG002
    ) -> GenerationOutput:
        self.call_count += 1
        self.prompts_received.append(prompt)

        raw_text = self._responses.pop(0) if self._responses else self._default_response

        prompt_tokens = len(self._tokenizer.encode(prompt.formatted_prompt))
        completion_tokens = len(self._tokenizer.encode(raw_text))

        return GenerationOutput(
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason="stop",
            latency_ms=1.5,
        )


# Ensure protocol conformance at module import
assert isinstance(MockGenerationProvider(), GenerationProviderProtocol)
