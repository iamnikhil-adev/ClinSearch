"""Domain models for the ClinSearch application service layer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from clinsearch.data.models.supporting import BaseDomainModel


class ApplicationStats(BaseDomainModel):
    """Runtime observability snapshot of the ClinSearch application service."""

    app_name: str = Field(description="Application name.")
    version: str = Field(description="Application version.")
    environment: str = Field(description="Runtime environment (e.g. development, production).")
    index_id: str = Field(description="Loaded search index identifier.")
    corpus_snapshot_id: str = Field(description="Corpus snapshot bound to the loaded index.")
    corpus_snapshot_digest: str = Field(description="SHA-256 digest of the bound corpus snapshot.")
    total_chunks: int = Field(ge=0, description="Total chunks resolvable in the loaded index.")
    models_loaded: dict[str, bool] = Field(
        description="Dictionary mapping neural model roles to whether weights are loaded in memory."
    )
    generation_mode: Literal["real", "mock"] = Field(
        description="Effective default generation mode."
    )
    device: str = Field(description="Execution device configured for neural components.")
