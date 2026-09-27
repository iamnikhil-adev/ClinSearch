"""Biomedical synthesis and evidence-grounded generation layer."""

from clinsearch.generation.citation import CitationValidator
from clinsearch.generation.evidence import EvidencePacker
from clinsearch.generation.exceptions import (
    AbstentionError,
    CitationValidationError,
    ContextOverflowError,
    GenerationError,
    InferenceError,
    MalformedOutputError,
    ModelLoadError,
)
from clinsearch.generation.hf_provider import HuggingFaceChatGenerator
from clinsearch.generation.mock_provider import MockGenerationProvider, MockTokenizer
from clinsearch.generation.models import (
    AnswerClaim,
    CitationValidationResult,
    EvidenceItem,
    GeneratedAnswer,
    GenerationConfig,
    GenerationProvenance,
    RagResponse,
    RetrievalProvenance,
    StageLatencies,
    ValidationProvenance,
)
from clinsearch.generation.parser import AnswerParser
from clinsearch.generation.pipeline import RagPipeline
from clinsearch.generation.prompt import PromptBuilder
from clinsearch.generation.protocols import (
    GenerationOutput,
    GenerationPrompt,
    GenerationProviderProtocol,
)

__all__ = [
    "AbstentionError",
    "AnswerClaim",
    "AnswerParser",
    "CitationValidationError",
    "CitationValidationResult",
    "CitationValidator",
    "ContextOverflowError",
    "EvidenceItem",
    "EvidencePacker",
    "GeneratedAnswer",
    "GenerationConfig",
    "GenerationError",
    "GenerationOutput",
    "GenerationPrompt",
    "GenerationProvenance",
    "GenerationProviderProtocol",
    "HuggingFaceChatGenerator",
    "InferenceError",
    "MalformedOutputError",
    "MockGenerationProvider",
    "MockTokenizer",
    "ModelLoadError",
    "PromptBuilder",
    "RagPipeline",
    "RagResponse",
    "RetrievalProvenance",
    "StageLatencies",
    "ValidationProvenance",
]
