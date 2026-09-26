"""Domain models representing NCBI ESearch results and diagnostics."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ESearchErrorList(BaseModel):
    """Diagnostic errors reported within a search response.

    Note: In NCBI E-utilities, errorlist contains query-parsing diagnostics
    such as unmatched search terms, which do not indicate transport or service failure.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phrases_not_found: tuple[str, ...] = Field(
        default=(),
        description="Search terms or phrases not found in NCBI indexes.",
    )
    fields_not_found: tuple[str, ...] = Field(
        default=(),
        description="Search field qualifiers that were invalid or unrecognized.",
    )

    @field_validator("phrases_not_found", "fields_not_found", mode="before")
    @classmethod
    def coerce_to_tuple(cls, v: Any) -> tuple[str, ...]:
        """Ensure input sequence is converted to an immutable tuple."""
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(str(item) for item in v)
        return (str(v),)


class ESearchWarningList(BaseModel):
    """Diagnostic warnings reported within an NCBI ESearch response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phrases_ignored: tuple[str, ...] = Field(
        default=(),
        description="Stop words or ignored terms dropped during query processing.",
    )
    quoted_phrases_not_found: tuple[str, ...] = Field(
        default=(),
        description="Exact quoted phrases not located in NCBI indices.",
    )
    output_messages: tuple[str, ...] = Field(
        default=(),
        description="Informational messages produced by NCBI search engine.",
    )

    @field_validator(
        "phrases_ignored", "quoted_phrases_not_found", "output_messages", mode="before"
    )
    @classmethod
    def coerce_to_tuple(cls, v: Any) -> tuple[str, ...]:
        """Ensure input sequence is converted to an immutable tuple."""
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(str(item) for item in v)
        return (str(v),)


class PubMedSearchResult(BaseModel):
    """Typed search result returned by NCBI ESearch endpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(
        description="Total number of PubMed records matching the query.",
    )
    retmax: int = Field(
        description="Maximum number of IDs retrieved in this response.",
    )
    retstart: int = Field(
        description="Index of first retrieved record in search results.",
    )
    id_list: tuple[str, ...] = Field(
        default=(),
        description="List of PubMed IDs (PMIDs) returned in this batch.",
    )
    webenv: str | None = Field(
        default=None,
        description="Web environment key for history server sessions.",
    )
    query_key: str | None = Field(
        default=None,
        description="Query key for referencing saved history server results.",
    )
    query_translation: str | None = Field(
        default=None,
        description="NCBI translation and term-mapping of the submitted query.",
    )
    error_list: ESearchErrorList = Field(
        default_factory=ESearchErrorList,
        description="Search diagnostics for unfound phrases or invalid fields.",
    )
    warning_list: ESearchWarningList = Field(
        default_factory=ESearchWarningList,
        description="Search diagnostics for ignored phrases or engine notices.",
    )

    @field_validator("id_list", mode="before")
    @classmethod
    def coerce_id_list(cls, v: Any) -> tuple[str, ...]:
        """Ensure id_list is converted to an immutable tuple of strings."""
        if v is None:
            return ()
        if isinstance(v, (list, tuple)):
            return tuple(str(item) for item in v)
        return (str(v),)
