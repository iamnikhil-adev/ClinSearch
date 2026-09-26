"""Exception hierarchy for the canonical document corpus layer."""


class CorpusError(Exception):
    """Base exception for all corpus-layer errors."""


class DocumentNotFoundError(CorpusError):
    """Raised when a requested document_id does not exist in the corpus."""

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        super().__init__(f"Document not found: '{document_id}'")


class DuplicateDocumentError(CorpusError):
    """Raised when attempting to add a document with an existing document_id."""

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        super().__init__(
            f"Document already exists: '{document_id}'. "
            "Use exist_ok=True for idempotent adds or upsert() for updates."
        )


class CorpusIntegrityError(CorpusError):
    """Raised when corpus storage is in an inconsistent or corrupted state."""
