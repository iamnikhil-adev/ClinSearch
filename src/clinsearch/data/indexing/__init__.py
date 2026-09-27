"""Indexing layer for dense vector and lexical retrieval.

Provides FAISS IndexFlatIP dense search and Okapi BM25 lexical search
with deterministic, reproducible results.
"""

from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.indexing.dense import FaissDenseIndex
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexAlreadyExistsError,
    IndexBuildError,
    IndexingError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from clinsearch.data.indexing.lexical import BM25LexicalIndex
from clinsearch.data.indexing.models import (
    DenseCandidate,
    IndexBuildIdentity,
    IndexConfig,
    IndexManifest,
    LexicalCandidate,
)
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService
from clinsearch.data.indexing.tokenizer import BiomedicalTokenizer

__all__ = [
    "BM25LexicalIndex",
    "BiomedicalTokenizer",
    "DenseCandidate",
    "FaissDenseIndex",
    "HybridIndexService",
    "IncompatibleIndexError",
    "IndexAlreadyExistsError",
    "IndexBuildError",
    "IndexBuildIdentity",
    "IndexConfig",
    "IndexManifest",
    "IndexNotFoundError",
    "IndexingError",
    "IndexIntegrityError",
    "IndexRepository",
    "LexicalCandidate",
    "build_persistent_index",
]
