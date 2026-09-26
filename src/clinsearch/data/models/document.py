"""Root aggregate model for canonical biomedical documents."""

from typing import Any

from pydantic import Field, field_validator

from clinsearch.data.models.supporting import (
    AbstractSection,
    Author,
    BaseDomainModel,
    DocumentIdentifiers,
    Journal,
    Provenance,
    PublicationDate,
    SubjectDescriptor,
    _empty_to_none,
)


class BiomedicalDocument(BaseDomainModel):
    """Canonical domain model for biomedical literature documents.

    Provider-independent: Decoupled from PubMed XML, Medline tags, or external
    service schemas. Serves as the central entity for storage, indexing, and retrieval.
    """

    document_id: str = Field(
        description="Deterministic internal document identity generated from identifiers."
    )
    identifiers: DocumentIdentifiers = Field(
        description="External persistent identifiers (PMID, PMCID, DOI, provider_id)."
    )
    title: str = Field(
        min_length=1,
        description="Primary document or article title.",
    )
    abstract: tuple[AbstractSection, ...] = Field(
        default=(),
        description="Ordered sequence of abstract sections.",
    )
    authors: tuple[Author, ...] = Field(
        default=(),
        description="Ordered sequence of document authors.",
    )
    journal: Journal | None = Field(
        default=None,
        description="Publication journal venue details.",
    )
    publication_date: PublicationDate = Field(
        description="Normalized publication date components with raw fallback.",
    )
    subjects: tuple[SubjectDescriptor, ...] = Field(
        default=(),
        description="Subject descriptors, MeSH terms, and author keywords.",
    )
    language: str | None = Field(
        default=None,
        description=(
            "Source-declared language code. Strictly None when not provided by source; "
            "never inferred."
        ),
    )
    publication_types: tuple[str, ...] = Field(
        default=(),
        description="Source-declared publication types (e.g. 'Journal Article', 'Clinical Trial').",
    )
    provenance: Provenance = Field(
        description="Ingestion provenance, timestamp, and provider telemetry.",
    )

    @field_validator("title", mode="before")
    @classmethod
    def validate_title_non_empty(cls, v: Any) -> str:
        """Validate title is a non-empty string."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Document title must contain non-whitespace characters.")
        return v.strip()

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, v: Any) -> str | None:
        """Normalize source-declared language code to lowercase without inferring English.

        If source provides nothing, returns None.
        """
        clean_v = _empty_to_none(v)
        if clean_v is None:
            return None
        return clean_v.lower()

    @field_validator("abstract", "authors", "subjects", "publication_types", mode="before")
    @classmethod
    def coerce_to_tuple(cls, v: Any) -> tuple[Any, ...]:
        """Convert sequence inputs to immutable tuples."""
        if v is None:
            return ()
        if isinstance(v, (list, tuple, set)):
            return tuple(v)
        return (v,)

    @property
    def full_abstract(self) -> str:
        """Concatenate all abstract sections into a unified readable text.

        Preserves section ordering and headings. Returns empty string if no
        abstract sections exist.
        """
        if not self.abstract:
            return ""

        formatted_sections: list[str] = []
        for section in self.abstract:
            if section.label:
                formatted_sections.append(f"{section.label}: {section.text}")
            else:
                formatted_sections.append(section.text)

        return "\n\n".join(formatted_sections)
