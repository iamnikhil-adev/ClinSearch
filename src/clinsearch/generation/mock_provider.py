"""Deterministic mock generation provider for offline unit and integration testing."""

from __future__ import annotations

import html
import json
import re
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


_EVIDENCE_ITEM_PATTERN = re.compile(
    r'<item id="(?P<eid>[^"]+)" doc_id="[^"]*">\s*(?P<text>.*?)\s*</item>', re.DOTALL
)
_QUESTION_PATTERN = re.compile(r"<user_question>\s*(?P<q>.*?)\s*</user_question>", re.DOTALL)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
_WORD_PATTERN = re.compile(r"[a-z0-9][a-z0-9\-/]*")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "what", "which", "that", "this", "were", "was", "are",
        "from", "into", "than", "then", "when", "does", "did", "how", "why", "who", "whom",
        "its", "their", "there", "these", "those", "have", "has", "had", "been", "being",
        "about", "after", "before", "between", "during", "over", "under", "observed", "effect",
        "effects", "study", "trial", "patients", "results", "plus", "versus", "among",
    }
)  # fmt: skip


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD_PATTERN.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


class ExtractiveMockProvider(MockGenerationProvider):
    """Offline provider that answers from the supplied evidence without a neural model.

    Instead of a canned response, it selects the evidence sentences that best overlap the
    question's content terms and returns them as cited claims in the strict JSON contract.
    When no evidence sentence shares a content term with the question it declares
    insufficient evidence, so the citation validator and abstention gate behave exactly as
    they would for a real model.
    """

    def __init__(self, max_claims: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._max_claims = max_claims

    @property
    def provider_id(self) -> str:
        return "mock-extractive"

    def generate(
        self,
        prompt: GenerationPrompt,
        config: GenerationConfig,
    ) -> GenerationOutput:
        if not self._responses:
            self._responses.append(self._build_extractive_response(prompt.user_prompt))
        return super().generate(prompt, config)

    def _build_extractive_response(self, user_prompt: str) -> str:
        question_match = _QUESTION_PATTERN.search(user_prompt)
        question = html.unescape(question_match.group("q")) if question_match else ""
        question_terms = _content_terms(question)
        # A sentence must share several of the question's content terms to count as evidence;
        # a single shared word such as "dose" is not enough to answer the question.
        min_overlap = max(2, -(-len(question_terms) // 3))

        scored: list[tuple[int, int, str, str]] = []
        for order, match in enumerate(_EVIDENCE_ITEM_PATTERN.finditer(user_prompt)):
            evidence_id = match.group("eid")
            text = " ".join(html.unescape(match.group("text")).split())
            best_sentence, best_score = "", 0
            for sentence in _SENTENCE_SPLIT_PATTERN.split(text):
                sentence = sentence.strip()
                if len(sentence) < 25:
                    continue
                score = len(question_terms & _content_terms(sentence))
                if score > best_score:
                    best_sentence, best_score = sentence, score
            if best_score >= min_overlap:
                scored.append((-best_score, order, evidence_id, best_sentence))

        selected = sorted(scored)[: self._max_claims]
        selected.sort(key=lambda item: item[1])  # restore retrieval order for readability

        if not selected:
            payload: dict[str, Any] = {
                "answer_text": (
                    "The retrieved literature does not contain evidence that addresses "
                    "this question."
                ),
                "claims": [],
                "citations_used": [],
                "insufficient_evidence": True,
            }
        else:
            claims = [
                {"claim_id": f"C{i}", "text": sentence, "citations": [evidence_id]}
                for i, (_, _, evidence_id, sentence) in enumerate(selected, start=1)
            ]
            payload = {
                "answer_text": " ".join(sentence for _, _, _, sentence in selected),
                "claims": claims,
                "citations_used": [evidence_id for _, _, evidence_id, _ in selected],
                "insufficient_evidence": False,
            }
        return json.dumps(payload, indent=2)


# Ensure protocol conformance at module import
assert isinstance(MockGenerationProvider(), GenerationProviderProtocol)
assert isinstance(ExtractiveMockProvider(), GenerationProviderProtocol)
