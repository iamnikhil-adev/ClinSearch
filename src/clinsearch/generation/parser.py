"""Strict JSON parsing and schema validation for model generation outputs."""

from __future__ import annotations

import json
import re

from pydantic import ValidationError

from clinsearch.generation.exceptions import MalformedOutputError
from clinsearch.generation.models import GeneratedAnswer


class AnswerParser:
    """Pure parsing and validation component for structured model generation outputs."""

    @staticmethod
    def parse(raw_text: str) -> GeneratedAnswer:
        """Parse raw model output into a strictly validated GeneratedAnswer instance.

        Args:
            raw_text: Raw string output emitted by generative model.

        Returns:
            Validated GeneratedAnswer domain model.

        Raises:
            MalformedOutputError: If output cannot be extracted, parsed, or validated.
        """
        if not raw_text or not raw_text.strip():
            raise MalformedOutputError("Model generation output is empty.")

        json_str = AnswerParser._extract_json_block(raw_text.strip())

        try:
            payload = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise MalformedOutputError(f"Failed to decode JSON from model output: {exc}") from exc

        if not isinstance(payload, dict):
            raise MalformedOutputError(
                f"Expected top-level JSON object (dict), got {type(payload).__name__}."
            )

        try:
            return GeneratedAnswer.model_validate(payload)
        except ValidationError as exc:
            raise MalformedOutputError(
                f"Model output violates GeneratedAnswer schema: {exc}"
            ) from exc

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """Extract JSON substring, stripping markdown code block fences if present."""
        # Check for ```json ... ``` markdown block
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Fallback to finding outermost curly braces
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1].strip()

        raise MalformedOutputError("No JSON object detected in model generation output.")
