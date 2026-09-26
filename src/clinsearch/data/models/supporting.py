"""Supporting value objects and component models for biomedical documents."""

import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Precompiled validation patterns
_PMID_RE = re.compile(r"^[1-9]\d*$")
_PMCID_RE = re.compile(r"^PMC\d+$")
_DOI_RE = re.compile(r"^10\.\d{4,9}/.+$")
_ORCID_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")


def _empty_to_none(value: Any) -> str | None:
    """Coerce empty or whitespace-only strings to None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    stripped_str = str(value).strip()
    return stripped_str if stripped_str else None


class BaseDomainModel(BaseModel):
    """Base class for domain models enforcing immutability and strict schemas."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


class DocumentIdentifiers(BaseDomainModel):
    """External persistent identifiers associated with a biomedical document.

    Performs structural format validation only. Does not contact remote services
    or verify identifier existence over the network.
    """

    pmid: str | None = Field(
        default=None,
        description="PubMed Identifier (unbounded positive decimal string).",
    )
    pmcid: str | None = Field(
        default=None,
        description="PubMed Central Identifier (PMC prefix with positive numeric suffix).",
    )
    doi: str | None = Field(
        default=None,
        description="Digital Object Identifier (normalized to lowercase without URL prefixes).",
    )
    provider_id: str | None = Field(
        default=None,
        description="Fallback source/repository-specific identifier for non-indexed documents.",
    )

    @field_validator("pmid", mode="before")
    @classmethod
    def normalize_pmid(cls, v: Any) -> str | None:
        """Normalize and validate positive decimal PMID."""
        clean = _empty_to_none(v)
        if clean is None:
            return None
        # Strip optional case-insensitive "PMID:" prefix
        if clean.upper().startswith("PMID:"):
            clean = clean[5:].strip()
        if not _PMID_RE.match(clean):
            raise ValueError(
                f"Invalid PMID '{clean}': must be an unbounded positive decimal integer "
                "with no leading zeros."
            )
        return clean

    @field_validator("pmcid", mode="before")
    @classmethod
    def normalize_pmcid(cls, v: Any) -> str | None:
        """Normalize and validate PMCID format."""
        clean = _empty_to_none(v)
        if clean is None:
            return None
        # Normalize lowercase/mixed case pmc prefix to uppercase PMC
        if clean.upper().startswith("PMC"):
            clean = "PMC" + clean[3:].strip()
        if not _PMCID_RE.match(clean):
            raise ValueError(
                f"Invalid PMCID '{clean}': must match pattern ^PMC\\d+$ without spaces or hyphens."
            )
        return clean

    @field_validator("doi", mode="before")
    @classmethod
    def normalize_doi(cls, v: Any) -> str | None:
        """Normalize DOI by stripping URL schemes and lowercasing."""
        clean = _empty_to_none(v)
        if clean is None:
            return None
        clean = clean.lower()
        for prefix in ("https://doi.org/", "http://dx.doi.org/", "http://doi.org/", "doi:"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :].strip()
        if not _DOI_RE.match(clean):
            raise ValueError(
                f"Invalid DOI syntax '{clean}': must start with '10.' followed by prefix/suffix."
            )
        return clean

    @field_validator("provider_id", mode="before")
    @classmethod
    def normalize_provider_id(cls, v: Any) -> str | None:
        """Coerce empty provider ID to None."""
        return _empty_to_none(v)

    @model_validator(mode="after")
    def check_at_least_one_identifier(self) -> DocumentIdentifiers:
        """Verify that at least one external identifier is provided."""
        if not any((self.pmid, self.pmcid, self.doi, self.provider_id)):
            raise ValueError(
                "DocumentIdentifiers requires at least one valid identifier "
                "(pmid, pmcid, doi, or provider_id)."
            )
        return self


def generate_document_id(identifiers: DocumentIdentifiers, source: str) -> str:
    """Generate a deterministic internal document identity from identifiers.

    Semantics:
        This is a deterministic, reproducible internal document identity constructed
        using a strict precedence rule:
            1. PMID:        clinsearch:pmid:<normalized_pmid>
            2. PMCID:       clinsearch:pmcid:<normalized_pmcid>
            3. DOI:         clinsearch:doi:<normalized_doi>
            4. provider_id: clinsearch:provider:<source>:<provider_id>

    Important Boundary:
        This function guarantees identical output for identical identifier inputs.
        It does NOT perform cross-source entity resolution (e.g. a record having
        PMID+DOI and another record having only DOI will produce different document_id
        values at M1.1). Global cross-source deduplication belongs to the M1.6 layer.
    """
    clean_source = source.strip().lower() if source else "unknown"
    if identifiers.pmid:
        return f"clinsearch:pmid:{identifiers.pmid}"
    if identifiers.pmcid:
        return f"clinsearch:pmcid:{identifiers.pmcid}"
    if identifiers.doi:
        return f"clinsearch:doi:{identifiers.doi}"
    if identifiers.provider_id:
        return f"clinsearch:provider:{clean_source}:{identifiers.provider_id}"
    raise ValueError("Cannot generate document_id without at least one identifier.")


class Author(BaseDomainModel):
    """Author representation supporting individuals, mononyms, and collective groups."""

    family_name: str | None = Field(default=None, description="Primary surname or family name.")
    given_name: str | None = Field(default=None, description="First or given names.")
    initials: str | None = Field(default=None, description="Author initials.")
    collective_name: str | None = Field(
        default=None, description="Corporate, committee, or group consortium name."
    )
    affiliations: tuple[str, ...] = Field(
        default=(), description="Institutional affiliations sequence."
    )
    orcid: str | None = Field(default=None, description="Standardized 16-character ORCID.")

    @field_validator("family_name", "given_name", "initials", "collective_name", mode="before")
    @classmethod
    def empty_strings_to_none(cls, v: Any) -> str | None:
        """Coerce empty name fields to None."""
        return _empty_to_none(v)

    @field_validator("affiliations", mode="before")
    @classmethod
    def coerce_affiliations_tuple(cls, v: Any) -> tuple[str, ...]:
        """Convert sequence of affiliations to tuple, dropping empty entries."""
        if not v:
            return ()
        if isinstance(v, (list, tuple, set)):
            cleaned = [str(item).strip() for item in v if str(item).strip()]
            return tuple(cleaned)
        if isinstance(v, str) and v.strip():
            return (v.strip(),)
        return ()

    @field_validator("orcid", mode="before")
    @classmethod
    def normalize_orcid(cls, v: Any) -> str | None:
        """Normalize ORCID by stripping URL prefixes and validating format."""
        clean = _empty_to_none(v)
        if clean is None:
            return None
        for prefix in ("https://orcid.org/", "http://orcid.org/"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :].strip()
        if not _ORCID_RE.match(clean):
            raise ValueError(
                f"Invalid ORCID '{clean}': must match format 0000-0002-1825-0097 "
                "with optional 'X' checksum."
            )
        return clean

    @model_validator(mode="after")
    def validate_name_presence(self) -> Author:
        """Verify that at least one name component is present."""
        if not any((self.family_name, self.given_name, self.initials, self.collective_name)):
            raise ValueError(
                "Author requires at least one of: family_name, given_name, initials, "
                "or collective_name."
            )
        return self

    @property
    def display_name(self) -> str:
        """Return formatted human-readable display string."""
        if self.collective_name:
            return self.collective_name
        if self.family_name and self.given_name:
            return f"{self.family_name}, {self.given_name}"
        if self.family_name and self.initials:
            return f"{self.family_name} {self.initials}"
        if self.family_name:
            return self.family_name
        if self.given_name:
            return self.given_name
        if self.initials:
            return self.initials
        return "Unknown Author"


class Journal(BaseDomainModel):
    """Journal publication venue details decoupled from provider-specific tags."""

    title: str = Field(min_length=1, description="Full journal title.")
    iso_abbreviation: str | None = Field(default=None, description="ISO abbreviation.")
    issn: str | None = Field(default=None, description="International Standard Serial Number.")
    volume: str | None = Field(default=None, description="Journal volume identifier.")
    issue: str | None = Field(default=None, description="Journal issue identifier.")
    pages: str | None = Field(default=None, description="Publication pagination or page range.")

    @field_validator("title", mode="before")
    @classmethod
    def validate_title_non_empty(cls, v: Any) -> str:
        """Validate journal title is non-empty string."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Journal title must contain non-whitespace characters.")
        return v.strip()

    @field_validator("iso_abbreviation", "issn", "volume", "issue", "pages", mode="before")
    @classmethod
    def optional_empty_to_none(cls, v: Any) -> str | None:
        """Coerce empty optional journal fields to None."""
        return _empty_to_none(v)


class PublicationDate(BaseDomainModel):
    """Normalized publication date with raw source fallback for imprecise dates.

    Preserves source truth: does not invent missing days or months. Validates real
    calendar dates when both month and day are present.
    """

    year: int = Field(ge=1800, le=2100, description="Normalized publication year.")
    month: int | None = Field(default=None, ge=1, le=12, description="Normalized month (1-12).")
    day: int | None = Field(default=None, ge=1, le=31, description="Normalized day (1-31).")
    raw_date: str | None = Field(
        default=None,
        description="Lossless representation of source date text (e.g. 'Winter 2023').",
    )

    @field_validator("raw_date", mode="before")
    @classmethod
    def normalize_raw_date(cls, v: Any) -> str | None:
        """Coerce empty raw date string to None."""
        return _empty_to_none(v)

    @model_validator(mode="after")
    def validate_calendar_date(self) -> PublicationDate:
        """Validate calendar consistency when month and day are provided."""
        if self.day is not None and self.month is None:
            raise ValueError("Publication day cannot be provided without a publication month.")
        if self.month is not None and self.day is not None:
            try:
                date(self.year, self.month, self.day)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid calendar date {self.year:04d}-{self.month:02d}-{self.day:02d}: {exc}"
                ) from exc
        return self

    @property
    def iso_date(self) -> str:
        """Return ISO-like representation for available date components."""
        if self.month is not None and self.day is not None:
            return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"
        if self.month is not None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}"


class AbstractSection(BaseDomainModel):
    """Section of an abstract.

    Unstructured abstracts are modeled as a single section with label=None.
    Structured abstracts have multiple sections with descriptive labels.
    """

    label: str | None = Field(
        default=None,
        description=(
            "Section heading (e.g. 'BACKGROUND', 'METHODS'), or None for unstructured text."
        ),
    )
    text: str = Field(min_length=1, description="Content text of this abstract section.")

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, v: Any) -> str | None:
        """Coerce empty label to None."""
        return _empty_to_none(v)

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, v: Any) -> str:
        """Ensure abstract text is a non-empty string."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Abstract section text must contain non-whitespace characters.")
        return v.strip()


class SubjectDescriptor(BaseDomainModel):
    """Subject term, MeSH heading, or keyword."""

    term: str = Field(min_length=1, description="Controlled term or keyword text.")
    qualifiers: tuple[str, ...] = Field(default=(), description="Subheadings or qualifiers.")
    is_major_topic: bool = Field(default=False, description="Primary focus indicator.")
    descriptor_type: Literal["mesh", "keyword", "unknown"] = Field(
        default="mesh", description="Controlled vocabulary category."
    )

    @field_validator("term", mode="before")
    @classmethod
    def validate_term(cls, v: Any) -> str:
        """Ensure descriptor term is non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("SubjectDescriptor term must contain non-whitespace characters.")
        return v.strip()

    @field_validator("qualifiers", mode="before")
    @classmethod
    def coerce_qualifiers_tuple(cls, v: Any) -> tuple[str, ...]:
        """Convert qualifiers to tuple of clean strings."""
        if not v:
            return ()
        if isinstance(v, (list, tuple, set)):
            cleaned = [str(item).strip() for item in v if str(item).strip()]
            return tuple(cleaned)
        if isinstance(v, str) and v.strip():
            return (v.strip(),)
        return ()


class Provenance(BaseDomainModel):
    """Ingestion provenance and audit trail.

    Note on Immutability:
        The canonical biomedical fields of BiomedicalDocument and component models
        are strictly immutable. The `metadata` dictionary holds arbitrary provider
        telemetry and is explicitly outside the deep-immutability guarantee.
    """

    source: str = Field(min_length=1, description="Ingestion source name (e.g. 'pubmed', 'pmc').")
    source_url: str | None = Field(default=None, description="Canonical source web URL.")
    ingested_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC ingestion timestamp.",
    )
    schema_version: str = Field(
        default="1.0.0", description="Domain model schema specification version."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Provider-specific ingestion telemetry. Outside deep-immutability guarantee.",
    )

    @field_validator("source", mode="before")
    @classmethod
    def validate_source(cls, v: Any) -> str:
        """Ensure provenance source identifier is non-empty."""
        if not isinstance(v, str) or not v.strip():
            raise ValueError("Provenance source must be a non-empty string.")
        return v.strip().lower()

    @field_validator("source_url", mode="before")
    @classmethod
    def normalize_source_url(cls, v: Any) -> str | None:
        """Coerce empty source URL to None."""
        return _empty_to_none(v)

    @field_validator("ingested_at")
    @classmethod
    def ensure_timezone_aware(cls, v: datetime) -> datetime:
        """Ensure ingestion timestamp has timezone information, defaulting to UTC."""
        if v.tzinfo is None:
            return v.replace(tzinfo=UTC)
        return v
