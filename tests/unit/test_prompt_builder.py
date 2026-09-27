"""Unit tests for PromptBuilder structural escaping and tokenizer budgeting."""

from __future__ import annotations

import pytest

from clinsearch.generation.exceptions import ContextOverflowError
from clinsearch.generation.mock_provider import MockTokenizer
from clinsearch.generation.models import EvidenceItem, GenerationConfig
from clinsearch.generation.prompt import PromptBuilder


def _make_evidence(eid: str, text: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=eid,
        chunk_id=f"chunk_{eid}",
        document_id="doc1",
        text=text,
        retrieval_rank=int(eid[1:]),
        retrieval_score=1.0,
        source_stage="fused",
        index_id="idx1",
    )


def test_structural_escaping_without_modifying_source() -> None:
    source_text = "Efficacy in <patients> with EGFR & KRAS mutations > 50%."
    evidence = (_make_evidence("E1", source_text),)
    config = GenerationConfig()
    tokenizer = MockTokenizer()

    prompt = PromptBuilder.build(
        question="What is the efficacy in <subgroups>?",
        evidence=evidence,
        config=config,
        tokenizer=tokenizer,
        context_limit=32768,
    )

    # Source text on evidence item remains 100% unaltered
    assert evidence[0].text == source_text

    # Escaped characters inside user_prompt
    assert "&lt;patients&gt;" in prompt.user_prompt
    assert "&amp; KRAS" in prompt.user_prompt
    assert "&lt;subgroups&gt;?" in prompt.user_prompt


def test_authoritative_tokenizer_budgeting_omission() -> None:
    # 3 evidence items, text length 100 each
    evidence = (
        _make_evidence("E1", "E1 " * 30),
        _make_evidence("E2", "E2 " * 30),
        _make_evidence("E3", "E3 " * 30),
    )
    config = GenerationConfig(max_new_tokens=100, safety_margin_tokens=50)
    tokenizer = MockTokenizer(char_per_token=4)

    # With high limit, all 3 items fit
    prompt_full = PromptBuilder.build("query", evidence, config, tokenizer, context_limit=4000)
    assert 'id="E1"' in prompt_full.user_prompt
    assert 'id="E2"' in prompt_full.user_prompt
    assert 'id="E3"' in prompt_full.user_prompt

    # Restrict context_limit so only E1 and E2 can fit
    # MockTokenizer counts len(text) // 4
    # Calculate tight limit
    tokens_3 = tokenizer.encode(prompt_full.formatted_prompt)
    tight_limit = len(tokens_3) + config.max_new_tokens + config.safety_margin_tokens - 10

    prompt_omitted = PromptBuilder.build(
        "query", evidence, config, tokenizer, context_limit=tight_limit
    )
    # E3 (lowest rank) must be deterministically omitted
    assert 'id="E1"' in prompt_omitted.user_prompt
    assert 'id="E2"' in prompt_omitted.user_prompt
    assert 'id="E3"' not in prompt_omitted.user_prompt


def test_context_overflow_error() -> None:
    config = GenerationConfig(max_new_tokens=500, safety_margin_tokens=500)
    tokenizer = MockTokenizer()
    # Impossibly small context limit
    with pytest.raises(ContextOverflowError, match="exceeding context limit of 100 tokens"):
        PromptBuilder.build("query", (), config, tokenizer, context_limit=100)


def test_prompt_fingerprint_determinism() -> None:
    evidence = (_make_evidence("E1", "text 1"),)
    config = GenerationConfig()
    tokenizer = MockTokenizer()

    p1 = PromptBuilder.build("query", evidence, config, tokenizer, 4000)
    p2 = PromptBuilder.build("query", evidence, config, tokenizer, 4000)
    assert p1.prompt_fingerprint == p2.prompt_fingerprint
    assert len(p1.prompt_fingerprint) == 16

    p3 = PromptBuilder.build("different query", evidence, config, tokenizer, 4000)
    assert p1.prompt_fingerprint != p3.prompt_fingerprint
