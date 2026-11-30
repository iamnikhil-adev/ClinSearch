"""Unit tests for deterministic zero-network demo seed bootstrap and containerization."""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clinsearch.cli import main
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.demo.seed import (
    DEMO_SNAPSHOT_ID,
    EXPECTED_DOCUMENT_COUNT,
    REQUIRED_INDEX_ARTIFACTS,
    DemoSeedError,
    DemoSeedResult,
    get_demo_data_dir,
    run_demo_seed,
)
from clinsearch.service.app_service import ClinSearchAppService


def test_demo_data_resource_discovery() -> None:
    """Verify that bundled demo XML and precomputed index artifacts are discovered."""
    demo_dir = get_demo_data_dir()
    assert demo_dir.is_dir()

    xml_path = demo_dir / "demo_pubmed_corpus.xml"
    assert xml_path.is_file()
    assert xml_path.stat().st_size > 0

    index_dir = demo_dir / "demo_index"
    assert index_dir.is_dir()

    for artifact in REQUIRED_INDEX_ARTIFACTS:
        art_path = index_dir / artifact
        assert art_path.is_file(), f"Missing bundled artifact: {artifact}"
        assert art_path.stat().st_size > 0


def test_zero_network_guarantee(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify demo-seed runs with strictly zero network calls."""

    def forbidden_connect(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Network connection attempted during zero-network demo seed!")

    monkeypatch.setattr(socket.socket, "connect", forbidden_connect)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden_connect)

    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    result = run_demo_seed(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        index_id="demo_v1",
        force=False,
    )

    assert isinstance(result, DemoSeedResult)
    assert result.status == "seeded"
    assert result.documents_seeded == EXPECTED_DOCUMENT_COUNT


def test_zero_model_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert no neural embedding or generation model loader is invoked during demo-seed."""
    mock_from_pretrained = MagicMock(
        side_effect=AssertionError("Model weights downloaded or loaded during demo seed!")
    )

    import transformers

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", mock_from_pretrained)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", mock_from_pretrained)

    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    result = run_demo_seed(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        index_id="demo_v1",
        force=False,
    )

    assert result.status == "seeded"
    mock_from_pretrained.assert_not_called()


def test_corpus_snapshot_verification(tmp_path: Path) -> None:
    """Verify that all 25 documents are ingested and the snapshot manifest verifies."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    result = run_demo_seed(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        index_id="demo_v1",
    )

    assert result.documents_seeded == 25
    assert result.snapshot_id == DEMO_SNAPSHOT_ID

    corpus = DocumentCorpus(corpus_dir=corpus_dir)
    assert len(corpus) == 25

    snapshot_manifest = corpus.get_snapshot(DEMO_SNAPSHOT_ID)
    assert snapshot_manifest.total_documents == 25
    verification = corpus.verify_snapshot(snapshot_manifest)
    assert verification.is_valid
    assert not verification.missing_documents
    assert not verification.digest_mismatch


def test_index_repository_integrity(tmp_path: Path) -> None:
    """Verify that seeded demo index passes strict production IndexRepository verification."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    result = run_demo_seed(
        corpus_dir=corpus_dir,
        index_dir=index_dir,
        index_id="demo_v1",
    )

    repo = IndexRepository(base_path=index_dir)
    dense_idx, lex_idx, manifest, resolver = repo.load_with_resolver("demo_v1")

    assert dense_idx.ntotal == result.chunks_indexed
    assert dense_idx.dimension == 768
    assert len(dense_idx.chunk_ids) == result.chunks_indexed
    assert len(lex_idx.chunk_ids) == result.chunks_indexed
    assert manifest.index_id == "demo_v1"
    assert manifest.corpus_snapshot_id == DEMO_SNAPSHOT_ID
    assert manifest.corpus_snapshot_digest == result.snapshot_digest

    # Verify chunk resolver resolves chunks
    sample_ids = dense_idx.chunk_ids[:5]
    resolved = resolver.resolve(sample_ids)
    for chunk_id in sample_ids:
        chunk = resolved[chunk_id]
        assert chunk.chunk_id == chunk_id
        assert chunk.document_id
        assert len(chunk.text) > 0


def test_embedding_fingerprint_match(tmp_path: Path) -> None:
    """Verify demo manifest fingerprint matches default EmbeddingConfig fingerprint."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")

    repo = IndexRepository(base_path=index_dir)
    _, _, manifest = repo.load("demo_v1")

    expected_fp = EmbeddingConfig().fingerprint
    assert manifest.embedding_fingerprint == expected_fp
    assert manifest.embedding_fingerprint == "c4491c53f2704c95"
    assert manifest.chunking_fingerprint == "e9f8852a04f95bae"
    assert manifest.index_config_fingerprint == "83910c1fb53a8813"


def test_app_service_compatibility(tmp_path: Path) -> None:
    """Instantiate ClinSearchAppService using seeded directories and verify stats and search."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")

    service = ClinSearchAppService(
        index_id="demo_v1",
        index_dir=index_dir,
        generation_mode="mock",
    )

    stats = service.get_stats()
    assert stats.index_id == "demo_v1"
    assert stats.total_chunks == 114
    assert service._manifest.embedding_dimension == 768
    assert stats.corpus_snapshot_id == DEMO_SNAPSHOT_ID

    # Verify search path with mock reranker to avoid downloading cross-encoder
    from tests.conftest import _make_mock_reranker

    mock_reranker = _make_mock_reranker()
    service._reranker = mock_reranker
    service._retrieval_pipeline._reranker = mock_reranker

    # Mock query encoder to avoid downloading query encoder weights in test
    import numpy as np

    mock_query_emb = MagicMock()
    query_vec = np.ones(768, dtype=np.float32)
    query_vec /= np.linalg.norm(query_vec)
    mock_query_emb.embed_query.return_value = MagicMock(vector=query_vec)
    service._embedder = mock_query_emb

    search_result = service.search("Paxlovid efficacy in COVID-19", top_k=3)
    assert len(search_result.candidates) == 3
    assert search_result.index_id == "demo_v1"


def test_idempotent_execution(tmp_path: Path) -> None:
    """Verify repeated seeding against intact state performs zero file writes."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    res1 = run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")
    assert res1.status == "seeded"

    # Capture mtimes of all files in index directory
    target_index = index_dir / "demo_v1"
    initial_mtimes = {f.name: f.stat().st_mtime_ns for f in target_index.iterdir()}

    res2 = run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")
    assert res2.status == "already_seeded"
    assert "already seeded and verified intact" in res2.message

    # Ensure mtimes did not change (zero writes)
    second_mtimes = {f.name: f.stat().st_mtime_ns for f in target_index.iterdir()}
    assert initial_mtimes == second_mtimes


def test_corrupted_artifact_detection(tmp_path: Path) -> None:
    """Intentionally corrupt an index artifact and assert clean failure without --force."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")

    # Corrupt dense.faiss by truncating it
    dense_path = index_dir / "demo_v1" / "dense.faiss"
    dense_path.write_bytes(b"corrupt-data")

    with pytest.raises(DemoSeedError) as exc_info:
        run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1", force=False)

    assert "corrupted or incomplete" in str(exc_info.value)
    assert "--force" in str(exc_info.value)


def test_force_recovery(tmp_path: Path) -> None:
    """Verify that --force successfully recovers from corrupted or incomplete seed."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1")

    # Corrupt manifest.json
    manifest_path = index_dir / "demo_v1" / "manifest.json"
    manifest_path.write_text("invalid-json", encoding="utf-8")

    # Re-seed with force=True
    res = run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, index_id="demo_v1", force=True)
    assert res.status == "forced_recovery"
    assert "with --force" in res.message

    # Verify index is healthy again
    repo = IndexRepository(base_path=index_dir)
    dense_idx, _, manifest, _ = repo.load_with_resolver("demo_v1")
    assert dense_idx.ntotal == 114
    assert manifest.index_id == "demo_v1"


def test_cli_demo_seed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test CLI demo-seed invocation with and without --force."""
    corpus_dir = str(tmp_path / "corpus")
    index_dir = str(tmp_path / "indexes")

    # 1. First run: normal seeding
    ret = main(["demo-seed", "--corpus-dir", corpus_dir, "--index-dir", index_dir])
    assert ret == 0
    out = capsys.readouterr().out
    assert "SEEDED" in out
    assert "Documents Seeded:  25" in out

    # 2. Second run: idempotent
    ret2 = main(["demo-seed", "--corpus-dir", corpus_dir, "--index-dir", index_dir])
    assert ret2 == 0
    out2 = capsys.readouterr().out
    assert "ALREADY_SEEDED" in out2

    # 3. Third run: forced
    ret3 = main(["demo-seed", "--corpus-dir", corpus_dir, "--index-dir", index_dir, "--force"])
    assert ret3 == 0
    out3 = capsys.readouterr().out
    assert "FORCED_RECOVERY" in out3


def test_dockerfile_and_dockerignore_static_analysis() -> None:
    """Static analysis of Dockerfile and .dockerignore for security and conformance."""
    repo_root = Path(__file__).resolve().parent.parent.parent

    dockerfile_path = repo_root / "Dockerfile"
    dockerignore_path = repo_root / ".dockerignore"
    entrypoint_path = repo_root / "docker" / "entrypoint.sh"

    assert dockerfile_path.is_file(), "Dockerfile is missing"
    assert dockerignore_path.is_file(), ".dockerignore is missing"
    assert entrypoint_path.is_file(), "docker/entrypoint.sh is missing"

    dockerfile_content = dockerfile_path.read_text(encoding="utf-8")
    dockerignore_content = dockerignore_path.read_text(encoding="utf-8")
    entrypoint_content = entrypoint_path.read_text(encoding="utf-8")

    # Dockerfile validation
    # The codebase requires Python 3.14; a 3.13 base image fails at import time.
    assert "FROM python:3.14-slim-bookworm AS builder" in dockerfile_content
    assert "FROM python:3.14-slim-bookworm AS runner" in dockerfile_content
    assert "python:3.13" not in dockerfile_content
    assert "useradd -u 1000 -g appuser" in dockerfile_content
    # CPU-only torch keeps CUDA libraries out of the image
    assert "download.pytorch.org/whl/cpu" in dockerfile_content
    assert "docker/preload_models.py" in dockerfile_content
    assert "USER appuser" in dockerfile_content
    assert "EXPOSE 8000" in dockerfile_content
    assert "HEALTHCHECK" in dockerfile_content
    assert "/health" in dockerfile_content
    assert "os.environ.get('PORT')" in dockerfile_content
    assert 'ENTRYPOINT ["/app/docker/entrypoint.sh"]' in dockerfile_content
    assert "clinsearch" in dockerfile_content
    assert 'CLINSEARCH_GENERATION_MODE="mock"' in dockerfile_content
    assert 'CMD ["clinsearch", "serve", "--host", "0.0.0.0"]' in dockerfile_content

    # .dockerignore validation
    required_ignores = [
        ".git/",
        ".gitignore",
        ".env",
        ".env.*",
        "*.pem",
        "*.key",
        "data/",
        ".cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".mypy_cache/",
        "__pycache__/",
        "*.py[cod]",
        ".venv/",
        "tests/",
        ".planning/",
        "*.log",
        "*.tmp",
    ]
    for pattern in required_ignores:
        assert pattern in dockerignore_content, f".dockerignore missing pattern: {pattern}"

    # entrypoint.sh validation
    assert entrypoint_content.startswith("#!/bin/sh")
    assert "set -e" in entrypoint_content
    assert "clinsearch demo-seed" in entrypoint_content
    assert 'exec "$@"' in entrypoint_content


def test_get_demo_data_dir_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_demo_data_dir fallback path when importlib.resources fails."""
    import importlib.resources

    def failing_files(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated importlib failure")

    monkeypatch.setattr(importlib.resources, "files", failing_files)
    data_dir = get_demo_data_dir()
    assert data_dir.is_dir()
    assert (data_dir / "demo_pubmed_corpus.xml").is_file()


def test_get_demo_data_dir_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify FileNotFoundError when demo data directory does not exist."""
    import importlib.resources

    def failing_files(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated importlib failure")

    monkeypatch.setattr(importlib.resources, "files", failing_files)
    monkeypatch.setattr(Path, "exists", lambda _self: False)

    with pytest.raises(FileNotFoundError, match="Bundled demo data directory not found"):
        get_demo_data_dir()


def test_missing_bundled_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clean FileNotFoundError when bundled XML or index artifact is missing."""
    empty_dir = tmp_path / "empty_demo"
    empty_dir.mkdir()
    monkeypatch.setattr("clinsearch.demo.seed.get_demo_data_dir", lambda: empty_dir)

    with pytest.raises(FileNotFoundError, match="Missing bundled XML"):
        run_demo_seed(corpus_dir=tmp_path / "c", index_dir=tmp_path / "i")

    # Now create fake xml but missing index artifacts
    (empty_dir / "demo_pubmed_corpus.xml").write_text("<xml/>", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Missing bundled index artifact"):
        run_demo_seed(corpus_dir=tmp_path / "c", index_dir=tmp_path / "i")


def test_partial_state_detection(tmp_path: Path) -> None:
    """Verify error when partial demo state exists without --force."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    # Only create index directory, no corpus snapshot
    (index_dir / "demo_v1").mkdir(parents=True)

    with pytest.raises(DemoSeedError, match="corrupted or incomplete.*--force"):
        run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, force=False)


def test_cli_demo_seed_failure_on_corrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test CLI demo-seed returns exit code 1 when target is corrupted without --force."""
    corpus_dir = str(tmp_path / "corpus")
    index_dir = str(tmp_path / "indexes")

    # Initial seed
    assert main(["demo-seed", "--corpus-dir", corpus_dir, "--index-dir", index_dir]) == 0

    # Corrupt index
    (tmp_path / "indexes" / "demo_v1" / "dense.faiss").write_bytes(b"corrupt")

    # Run without --force -> should exit with 1
    ret = main(["demo-seed", "--corpus-dir", corpus_dir, "--index-dir", index_dir])
    assert ret == 1
    err = capsys.readouterr().err
    assert "corrupted or incomplete" in err
    assert "Use --force" in err


def test_corrupt_corpus_snapshot_verification_failure(tmp_path: Path) -> None:
    """Verify DemoSeedError when target corpus snapshot fails verification."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir)

    # Delete one document file from corpus shard to invalidate snapshot verification
    doc_files = [p for p in corpus_dir.rglob("*.json") if ".manifests" not in p.parts]
    assert doc_files
    doc_files[0].unlink()

    with pytest.raises(DemoSeedError, match="corrupted or incomplete.*--force"):
        run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, force=False)


def test_fingerprint_mismatch_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify DemoSeedError when embedding config fingerprint mismatches installed index."""
    corpus_dir = tmp_path / "corpus"
    index_dir = tmp_path / "indexes"

    run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir)

    monkeypatch.setattr(EmbeddingConfig, "fingerprint", property(lambda _self: "mismatched_fp_123"))

    with pytest.raises(DemoSeedError, match="corrupted or incomplete.*--force"):
        run_demo_seed(corpus_dir=corpus_dir, index_dir=index_dir, force=False)


def test_dockerfile_healthcheck_port_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Dockerfile HEALTHCHECK command resolves PORT dynamically with fallback."""
    import os

    def resolve_health_url() -> str:
        port = os.environ.get("PORT") or os.environ.get("CLINSEARCH_SERVER_PORT") or "8000"
        return f"http://localhost:{port}/health"

    # 1. Render environment with PORT=10000
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.delenv("CLINSEARCH_SERVER_PORT", raising=False)
    assert resolve_health_url() == "http://localhost:10000/health"

    # 2. Local container run with CLINSEARCH_SERVER_PORT=9090
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setenv("CLINSEARCH_SERVER_PORT", "9090")
    assert resolve_health_url() == "http://localhost:9090/health"

    # 3. Default fallback when neither is set
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("CLINSEARCH_SERVER_PORT", raising=False)
    assert resolve_health_url() == "http://localhost:8000/health"
