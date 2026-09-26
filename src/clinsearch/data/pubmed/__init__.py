"""NCBI / PubMed API client package for ClinSearch."""

from clinsearch.data.pubmed.batch import (
    DEFAULT_BATCH_SIZE,
    MAX_BATCH_SIZE,
    chunk_pmids,
    normalize_pmid,
)
from clinsearch.data.pubmed.client import PubMedClient
from clinsearch.data.pubmed.config import (
    NCBI_AUTHENTICATED_RPS_CEILING,
    NCBI_UNAUTHENTICATED_RPS_CEILING,
    PUBMED_DATABASE,
    PubMedConfig,
)
from clinsearch.data.pubmed.exceptions import (
    PubMedAPIError,
    PubMedConfigurationError,
    PubMedError,
    PubMedHTTPError,
    PubMedParseError,
    PubMedPipelineError,
    PubMedRateLimitError,
    PubMedRecordParseError,
    PubMedRequestError,
    PubMedResponseError,
    PubMedServerError,
    PubMedTimeoutError,
)
from clinsearch.data.pubmed.models import (
    ESearchErrorList,
    ESearchWarningList,
    PubMedSearchResult,
    RawPubMedResponse,
)
from clinsearch.data.pubmed.parser import (
    ParsedBatch,
    ParsedRecordFailure,
    PubMedArticleParser,
)
from clinsearch.data.pubmed.pipeline import PubMedIngestionPipeline
from clinsearch.data.pubmed.pipeline_models import (
    BatchFailure,
    BatchIngestionSummary,
    IngestionParameters,
    IngestionResult,
    PmidIngestionRequest,
    QueryIngestionRequest,
    RecordFailure,
)
from clinsearch.data.pubmed.raw_store import RawPubMedStore

__all__ = [
    "BatchFailure",
    "BatchIngestionSummary",
    "DEFAULT_BATCH_SIZE",
    "ESearchErrorList",
    "ESearchWarningList",
    "IngestionParameters",
    "IngestionResult",
    "MAX_BATCH_SIZE",
    "NCBI_AUTHENTICATED_RPS_CEILING",
    "NCBI_UNAUTHENTICATED_RPS_CEILING",
    "PUBMED_DATABASE",
    "ParsedBatch",
    "ParsedRecordFailure",
    "PmidIngestionRequest",
    "PubMedAPIError",
    "PubMedArticleParser",
    "PubMedClient",
    "PubMedConfig",
    "PubMedConfigurationError",
    "PubMedError",
    "PubMedHTTPError",
    "PubMedIngestionPipeline",
    "PubMedParseError",
    "PubMedPipelineError",
    "PubMedRateLimitError",
    "PubMedRecordParseError",
    "PubMedRequestError",
    "PubMedResponseError",
    "PubMedSearchResult",
    "PubMedServerError",
    "PubMedTimeoutError",
    "QueryIngestionRequest",
    "RawPubMedResponse",
    "RawPubMedStore",
    "RecordFailure",
    "chunk_pmids",
    "normalize_pmid",
]
