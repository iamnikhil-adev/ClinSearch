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
from clinsearch.data.pubmed.parser import PubMedArticleParser
from clinsearch.data.pubmed.raw_store import RawPubMedStore

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "MAX_BATCH_SIZE",
    "NCBI_AUTHENTICATED_RPS_CEILING",
    "NCBI_UNAUTHENTICATED_RPS_CEILING",
    "PUBMED_DATABASE",
    "ESearchErrorList",
    "ESearchWarningList",
    "PubMedAPIError",
    "PubMedArticleParser",
    "PubMedClient",
    "PubMedConfig",
    "PubMedConfigurationError",
    "PubMedError",
    "PubMedHTTPError",
    "PubMedParseError",
    "PubMedRateLimitError",
    "PubMedRecordParseError",
    "PubMedRequestError",
    "PubMedResponseError",
    "PubMedSearchResult",
    "PubMedServerError",
    "PubMedTimeoutError",
    "RawPubMedResponse",
    "RawPubMedStore",
    "chunk_pmids",
    "normalize_pmid",
]
