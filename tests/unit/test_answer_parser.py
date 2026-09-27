"""Unit tests for AnswerParser strict JSON parsing and schema validation."""

from __future__ import annotations

import pytest

from clinsearch.generation.exceptions import MalformedOutputError
from clinsearch.generation.parser import AnswerParser


def test_parse_valid_json_plain() -> None:
    raw = """{
        "answer_text": "Paxlovid reduces hospitalization in high-risk COVID-19 patients.",
        "claims": [
            {
                "claim_id": "C1",
                "text": "Hospitalization was reduced by 89%.",
                "citations": ["E1", "E2"]
            }
        ],
        "citations_used": ["E1", "E2"],
        "insufficient_evidence": false
    }"""
    answer = AnswerParser.parse(raw)
    assert answer.answer_text.startswith("Paxlovid reduces")
    assert len(answer.claims) == 1
    assert answer.claims[0].claim_id == "C1"
    assert answer.claims[0].citations == ("E1", "E2")
    assert answer.citations_used == ("E1", "E2")
    assert answer.insufficient_evidence is False


def test_parse_valid_json_markdown_block() -> None:
    raw = """Here is the evidence synthesis:
```json
{
  "answer_text": "No evidence was found for this clinical condition.",
  "claims": [],
  "citations_used": [],
  "insufficient_evidence": true
}
```
Thank you."""
    answer = AnswerParser.parse(raw)
    assert answer.insufficient_evidence is True
    assert answer.claims == ()
    assert answer.citations_used == ()


def test_parse_empty_or_whitespace_fails() -> None:
    with pytest.raises(MalformedOutputError, match="Model generation output is empty"):
        AnswerParser.parse("")
    with pytest.raises(MalformedOutputError, match="Model generation output is empty"):
        AnswerParser.parse("   \n  ")


def test_parse_broken_json_fails() -> None:
    with pytest.raises(MalformedOutputError, match="Failed to decode JSON"):
        AnswerParser.parse("{ invalid json: missing quotes }")


def test_parse_missing_json_object_fails() -> None:
    with pytest.raises(MalformedOutputError, match="No JSON object detected"):
        AnswerParser.parse("Just plain unstructured conversation without braces.")


def test_parse_bracketed_citation_rejected_by_schema() -> None:
    # Machine citations must be plain E1, not [E1]
    raw = """{
        "answer_text": "Some text",
        "claims": [
            {
                "claim_id": "C1",
                "text": "Some statement",
                "citations": ["[E1]"]
            }
        ],
        "citations_used": ["[E1]"],
        "insufficient_evidence": false
    }"""
    with pytest.raises(MalformedOutputError, match="Citation ID must be plain format"):
        AnswerParser.parse(raw)


def test_parse_e0_citation_rejected_by_schema() -> None:
    # E0 is zero-indexed and not allowed; citations must start at E1
    raw = """{
        "answer_text": "Some text",
        "claims": [
            {
                "claim_id": "C1",
                "text": "Some statement",
                "citations": ["E0"]
            }
        ],
        "citations_used": ["E0"],
        "insufficient_evidence": false
    }"""
    with pytest.raises(MalformedOutputError, match="Citation ID must be plain format"):
        AnswerParser.parse(raw)
