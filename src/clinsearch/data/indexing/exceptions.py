"""Exception hierarchy for the indexing layer.

Named IndexingError (not IndexError) to avoid shadowing Python's built-in IndexError.
"""


class IndexingError(Exception):
    """Base exception for all indexing-layer errors."""


class IndexBuildError(IndexingError):
    """Raised when index construction fails due to invalid inputs."""


class IndexIntegrityError(IndexingError):
    """Raised when a loaded index artifact is corrupted or incompatible."""


class IndexNotFoundError(IndexingError):
    """Raised when a requested index_id does not exist on disk."""


class IncompatibleIndexError(IndexingError):
    """Raised on fingerprint, normalization, or dimension mismatches."""


class IndexAlreadyExistsError(IndexingError):
    """Raised when index_id already exists and overwrite is False."""
