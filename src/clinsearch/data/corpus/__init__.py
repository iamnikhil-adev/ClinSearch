"""Canonical document corpus package — provider-independent persistent storage."""

from clinsearch.data.corpus.exceptions import (
    CorpusError,
    CorpusIntegrityError,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from clinsearch.data.corpus.ingest import CorpusIngestionResult, ingest_to_corpus
from clinsearch.data.corpus.models import (
    BatchAddResult,
    CorpusManifest,
    CorpusStats,
    CorpusVerificationResult,
    DocumentEnvelope,
    ManifestDocumentEntry,
    StoredDocumentMetadata,
)
from clinsearch.data.corpus.repository import DocumentCorpus

__all__ = [
    "BatchAddResult",
    "CorpusError",
    "CorpusIngestionResult",
    "CorpusIntegrityError",
    "CorpusManifest",
    "CorpusStats",
    "CorpusVerificationResult",
    "DocumentCorpus",
    "DocumentEnvelope",
    "DocumentNotFoundError",
    "DuplicateDocumentError",
    "ManifestDocumentEntry",
    "StoredDocumentMetadata",
    "ingest_to_corpus",
]
