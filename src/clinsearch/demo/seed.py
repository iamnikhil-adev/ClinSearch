"""Deterministic, zero-network demo seed bootstrap for ClinSearch.

Provides local bootstrapping of a curated PubMed corpus (25 real COVID-19 antiviral trials)
and precomputed hybrid index artifacts with zero network requests and zero model loading.
"""

from __future__ import annotations

import importlib.resources
import logging
import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.pubmed.parser import PubMedArticleParser

logger = logging.getLogger("clinsearch.demo")

DEMO_SNAPSHOT_ID = "demo_snap_v1"
DEMO_INDEX_ID = "demo_v1"
EXPECTED_DOCUMENT_COUNT = 25
REQUIRED_INDEX_ARTIFACTS = (
    "manifest.json",
    "dense.faiss",
    "chunk_ids.json",
    "lexical.json",
    "chunks.jsonl",
)


class DemoSeedError(Exception):
    """Raised when demo seed initialization, verification, or recovery fails."""


class DemoSeedResult(BaseModel):
    """Typed outcome result from running demo seed bootstrap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = Field(
        description="Result status: 'seeded', 'already_seeded', or 'forced_recovery'."
    )
    message: str = Field(description="User-facing descriptive outcome message.")
    documents_seeded: int = Field(ge=0, description="Total documents in demo corpus.")
    chunks_indexed: int = Field(ge=0, description="Total chunks in demo index.")
    snapshot_id: str = Field(description="Corpus snapshot identifier.")
    snapshot_digest: str = Field(description="Corpus snapshot SHA-256 digest.")
    index_id: str = Field(description="Search index identifier.")
    corpus_dir: Path = Field(description="Target document corpus directory.")
    index_dir: Path = Field(description="Target search indexes directory.")


def get_demo_data_dir() -> Path:
    """Resolve directory containing bundled demo data package resources.

    Guarantees robust discovery across source checkouts, installed wheels,
    and Docker containers without relying on the current working directory.
    """
    try:
        ref = importlib.resources.files("clinsearch.demo") / "data"
        data_path = Path(str(ref))
        if data_path.exists():
            return data_path
    except Exception as exc:
        logger.debug(
            "importlib.resources resolution failed: %s; falling back to file relative path", exc
        )

    fallback = Path(__file__).resolve().parent / "data"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(f"Bundled demo data directory not found at {fallback}.")


def run_demo_seed(
    *,
    corpus_dir: Path | str,
    index_dir: Path | str,
    index_id: str = DEMO_INDEX_ID,
    force: bool = False,
) -> DemoSeedResult:
    """Bootstrap demo corpus and precomputed hybrid index deterministically and offline.

    Parameters
    ----------
    corpus_dir : Path | str
        Destination directory for the canonical document corpus.
    index_dir : Path | str
        Destination directory for persistent search indexes.
    index_id : str, default="demo_v1"
        Search index identifier to install and verify.
    force : bool, default=False
        If True, overwrites existing demo index and snapshot artifacts.

    Returns
    -------
    DemoSeedResult
        Summary of the seeding outcome.

    Raises
    ------
    DemoSeedError
        If artifacts are corrupted without --force, or if verification fails.
    """
    target_corpus_dir = Path(corpus_dir).resolve()
    target_index_dir = Path(index_dir).resolve()
    target_index_path = target_index_dir / index_id
    target_snapshot_manifest = (
        target_corpus_dir / ".manifests" / f"manifest_{DEMO_SNAPSHOT_ID}.json"
    )

    demo_data_dir = get_demo_data_dir()
    bundled_xml = demo_data_dir / "demo_pubmed_corpus.xml"
    bundled_index_dir = demo_data_dir / "demo_index"

    if not bundled_xml.is_file():
        raise FileNotFoundError(f"Missing bundled XML fixture at {bundled_xml}.")
    for artifact in REQUIRED_INDEX_ARTIFACTS:
        if not (bundled_index_dir / artifact).is_file():
            raise FileNotFoundError(
                f"Missing bundled index artifact at {bundled_index_dir / artifact}."
            )

    # 1. Check Warm State / Idempotency
    has_target_index = target_index_path.exists()
    has_target_snapshot = target_snapshot_manifest.is_file()

    if (has_target_index or has_target_snapshot) and not force:
        try:
            if not has_target_index or not has_target_snapshot:
                raise DemoSeedError(
                    f"Partial demo state detected: index_exists={has_target_index}, "
                    f"snapshot_exists={has_target_snapshot}."
                )

            # Validate corpus snapshot
            corpus = DocumentCorpus(corpus_dir=target_corpus_dir)
            snapshot_manifest = corpus.get_snapshot(DEMO_SNAPSHOT_ID)
            verification = corpus.verify_snapshot(snapshot_manifest)
            if not verification.is_valid:
                raise DemoSeedError(f"Corpus verification failed: {verification}.")

            # Validate index artifacts through production IndexRepository
            repo = IndexRepository(base_path=target_index_dir)
            dense_idx, lex_idx, manifest, resolver = repo.load_with_resolver(index_id)

            # Validate embedding fingerprint compatibility
            embed_config = EmbeddingConfig()
            if manifest.embedding_fingerprint != embed_config.fingerprint:
                raise DemoSeedError(
                    f"Index embedding fingerprint '{manifest.embedding_fingerprint}' "
                    f"does not match active embedding configuration "
                    f"'{embed_config.fingerprint}'."
                )

            return DemoSeedResult(
                status="already_seeded",
                message=(
                    "Demo corpus and index already seeded and verified intact. No changes made."
                ),
                documents_seeded=len(snapshot_manifest.documents),
                chunks_indexed=dense_idx.ntotal,
                snapshot_id=DEMO_SNAPSHOT_ID,
                snapshot_digest=snapshot_manifest.snapshot_digest,
                index_id=index_id,
                corpus_dir=target_corpus_dir,
                index_dir=target_index_dir,
            )
        except Exception as exc:
            raise DemoSeedError(
                f"Existing demo artifacts are corrupted or incomplete at {target_index_path}. "
                "Use --force to re-seed."
            ) from exc

    # 2. Force Cleanup of Previous Artifacts if requested
    if force:
        if target_index_path.exists():
            shutil.rmtree(target_index_path)
        if target_snapshot_manifest.is_file():
            target_snapshot_manifest.unlink()

    # 3. Parse bundled XML into canonical documents
    xml_bytes = bundled_xml.read_bytes()
    parser = PubMedArticleParser()
    batch = parser.parse_batch(xml_bytes)

    if len(batch.documents) != EXPECTED_DOCUMENT_COUNT:
        raise DemoSeedError(
            f"Expected {EXPECTED_DOCUMENT_COUNT} documents in demo XML fixture, "
            f"got {len(batch.documents)}."
        )

    # Pin ingestion timestamp for deterministic content hashing and snapshot verification
    from datetime import UTC, datetime

    fixed_ingestion_time = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
    pinned_docs = tuple(
        doc.model_copy(
            update={
                "provenance": doc.provenance.model_copy(
                    update={"ingested_at": fixed_ingestion_time}
                )
            }
        )
        for doc in batch.documents
    )

    # 4. Ingest documents into DocumentCorpus and create snapshot
    target_corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus = DocumentCorpus(corpus_dir=target_corpus_dir)
    corpus.add_batch(pinned_docs, exist_ok=True)

    snapshot_manifest = corpus.create_snapshot(snapshot_id=DEMO_SNAPSHOT_ID)
    verification = corpus.verify_snapshot(snapshot_manifest)
    if not verification.is_valid:
        raise DemoSeedError(f"Fresh corpus snapshot verification failed for '{DEMO_SNAPSHOT_ID}'.")

    # 5. Copy precomputed index artifacts into target directory
    target_index_dir.mkdir(parents=True, exist_ok=True)
    target_index_path.mkdir(parents=True, exist_ok=True)

    for artifact in REQUIRED_INDEX_ARTIFACTS:
        shutil.copy2(bundled_index_dir / artifact, target_index_path / artifact)

    # 6. Verify installed index using production IndexRepository
    repo = IndexRepository(base_path=target_index_dir)
    try:
        dense_idx, lex_idx, manifest, resolver = repo.load_with_resolver(index_id)
    except Exception as exc:
        raise DemoSeedError(f"Index verification failed after seeding: {exc}") from exc

    embed_config = EmbeddingConfig()
    if manifest.embedding_fingerprint != embed_config.fingerprint:
        raise DemoSeedError(
            f"Seeded index embedding fingerprint '{manifest.embedding_fingerprint}' does not match "
            f"active configuration '{embed_config.fingerprint}'."
        )

    status_str = "forced_recovery" if force else "seeded"
    msg_str = (
        "Demo seed completed successfully with --force."
        if force
        else f"Demo corpus and index successfully seeded into {index_id}."
    )

    return DemoSeedResult(
        status=status_str,
        message=msg_str,
        documents_seeded=len(batch.documents),
        chunks_indexed=dense_idx.ntotal,
        snapshot_id=DEMO_SNAPSHOT_ID,
        snapshot_digest=snapshot_manifest.snapshot_digest,
        index_id=index_id,
        corpus_dir=target_corpus_dir,
        index_dir=target_index_dir,
    )
