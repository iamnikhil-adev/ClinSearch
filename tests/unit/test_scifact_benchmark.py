"""Offline unit tests for the BEIR SciFact benchmark runner.

The real benchmark downloads SciFact and loads MedCPT models. These tests replace the
``beir`` and ``datasets`` packages with small in-memory fakes and use deterministic
offline embedders, so the full pipeline runs end to end on a tiny corpus.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from clinsearch.data.chunking.chunker import BiomedicalChunker
from clinsearch.data.chunking.models import ChunkMetadata, DocumentChunk, SourceSpan
from clinsearch.data.embeddings.exceptions import DimensionMismatchError
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import EmbeddingConfig
from clinsearch.evaluation import scifact_benchmark as sb
from clinsearch.evaluation.beir import convert_beir_corpus_to_documents
from tests.conftest import MockOfflineEmbedder, _make_mock_reranker

# --------------------------------------------------------------------------------------
# Fixtures and fakes
# --------------------------------------------------------------------------------------

_CORPUS: dict[str, dict[str, str]] = {
    "d1": {
        "title": "Statin therapy and cardiovascular outcomes",
        "text": "Statins reduce major cardiovascular events in patients with high LDL cholesterol.",
    },
    "d2": {
        "title": "Antiviral treatment for COVID-19",
        "text": "Nirmatrelvir with ritonavir lowered hospitalization among unvaccinated adults.",
    },
    "d3": {
        "title": "Metformin and glycemic control",
        "text": "Metformin improved HbA1c levels in adults with newly diagnosed type 2 diabetes.",
    },
}
_QUERIES: dict[str, str] = {
    "q1": "Do statins reduce cardiovascular events?",
    "q2": "Does nirmatrelvir reduce COVID-19 hospitalization?",
}
_QRELS: dict[str, dict[str, int]] = {"q1": {"d1": 1}, "q2": {"d2": 1}}


def _write_beir_folder(folder: Path) -> None:
    """Write a minimal BEIR-format dataset folder."""
    (folder / "qrels").mkdir(parents=True, exist_ok=True)
    with open(folder / "corpus.jsonl", "w", encoding="utf-8") as f:
        for doc_id, item in _CORPUS.items():
            f.write(json.dumps({"_id": doc_id, **item}) + "\n")
    with open(folder / "queries.jsonl", "w", encoding="utf-8") as f:
        for qid, text in _QUERIES.items():
            f.write(json.dumps({"_id": qid, "text": text}) + "\n")
    with open(folder / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, targets in _QRELS.items():
            for tid, score in targets.items():
                f.write(f"{qid}\t{tid}\t{score}\n")


class _FakeGenericDataLoader:
    """Small stand-in for beir.datasets.data_loader.GenericDataLoader."""

    def __init__(self, data_folder: str) -> None:
        self._folder = Path(data_folder)

    def load(
        self, split: str = "test"
    ) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
        corpus: dict[str, dict[str, str]] = {}
        for line in (self._folder / "corpus.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            corpus[row["_id"]] = {"title": row["title"], "text": row["text"]}
        queries: dict[str, str] = {}
        for line in (self._folder / "queries.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            queries[row["_id"]] = row["text"]
        qrels: dict[str, dict[str, int]] = {}
        lines = (self._folder / "qrels" / f"{split}.tsv").read_text(encoding="utf-8")
        for line in lines.splitlines()[1:]:
            qid, tid, score = line.split("\t")
            qrels.setdefault(qid, {})[tid] = int(score)
        return corpus, queries, qrels


def _install_fake_beir(
    monkeypatch: pytest.MonkeyPatch, download: Any = None
) -> types.SimpleNamespace:
    """Register fake ``beir`` modules in ``sys.modules``."""
    util = types.SimpleNamespace(download_and_unzip=download or MagicMock())
    beir_mod = types.ModuleType("beir")
    beir_mod.util = util  # type: ignore[attr-defined]
    datasets_pkg = types.ModuleType("beir.datasets")
    loader_mod = types.ModuleType("beir.datasets.data_loader")
    loader_mod.GenericDataLoader = _FakeGenericDataLoader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "beir", beir_mod)
    monkeypatch.setitem(sys.modules, "beir.util", util)
    monkeypatch.setitem(sys.modules, "beir.datasets", datasets_pkg)
    monkeypatch.setitem(sys.modules, "beir.datasets.data_loader", loader_mod)
    return util


def _make_chunk(chunk_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=f"doc_{chunk_id}",
        chunk_index=0,
        text=text,
        metadata=ChunkMetadata(
            source_spans=(
                SourceSpan(
                    source_type="abstract", section_index=0, start_char=0, end_char=len(text)
                ),
            ),
            section_labels=("BACKGROUND",),
            is_title_chunk=False,
        ),
        character_count=len(text),
        word_count=len(text.split()),
        estimated_token_count=max(1, (len(text) + 2) // 4),
        chunker_version="v1.0.0_abcdef1234567890",
    )


class _ModelOutput:
    def __init__(self, hidden: torch.Tensor) -> None:
        self._hidden = hidden

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._hidden


def _mock_encoder(hidden_dim: int = 768) -> tuple[MagicMock, MagicMock]:
    tokenizer = MagicMock()
    model = MagicMock()

    def tokenize(batch_texts: list[str], **_kwargs: object) -> dict[str, torch.Tensor]:
        n = len(batch_texts)
        return {
            "input_ids": torch.ones((n, 6), dtype=torch.long),
            "attention_mask": torch.ones((n, 6), dtype=torch.long),
        }

    def forward(**inputs: torch.Tensor) -> _ModelOutput:
        n, seq = inputs["input_ids"].shape
        return _ModelOutput(torch.ones((n, seq, hidden_dim), dtype=torch.float32))

    tokenizer.side_effect = tokenize
    model.side_effect = forward
    return tokenizer, model


# --------------------------------------------------------------------------------------
# BEIR conversion: text cap
# --------------------------------------------------------------------------------------


def test_convert_beir_corpus_caps_long_abstracts() -> None:
    title = "Long abstract"
    corpus = {"d_long": {"title": title, "text": "word " * 5000}}

    docs = convert_beir_corpus_to_documents(corpus)

    text = docs[0].abstract[0].text
    assert len(text) <= 9800 - len(title)
    assert text == text.rstrip()


# --------------------------------------------------------------------------------------
# CachedMedCPTEmbedder
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_cached_embedder_computes_then_hits_cache(tmp_path: Path, pooling: str) -> None:
    tokenizer, model = _mock_encoder()
    base = MedCPTEmbedder(doc_tokenizer=tokenizer, doc_model=model)
    cache_path = tmp_path / "cache" / "emb.npz"
    embedder = sb.CachedMedCPTEmbedder(cache_path=cache_path, base_embedder=base)
    config = EmbeddingConfig(device="cpu", batch_size=2, pooling_strategy=pooling)  # type: ignore[arg-type]
    chunks = [_make_chunk(f"c{i}", f"chunk text {i}") for i in range(3)]

    first = embedder.embed_chunks(chunks, config)

    assert cache_path.is_file()
    assert first.vectors.shape == (3, 768)
    assert first.chunk_ids == ("c0", "c1", "c2")
    np.testing.assert_allclose(np.linalg.norm(first.vectors, axis=1), 1.0, rtol=1e-5)

    calls_before = model.call_count
    second = embedder.embed_chunks(chunks, config)

    assert model.call_count == calls_before  # served from cache
    np.testing.assert_allclose(second.vectors, first.vectors)


def test_cached_embedder_recomputes_on_chunk_id_mismatch(tmp_path: Path) -> None:
    tokenizer, model = _mock_encoder()
    base = MedCPTEmbedder(doc_tokenizer=tokenizer, doc_model=model)
    cache_path = tmp_path / "emb.npz"
    np.savez_compressed(
        cache_path, vectors=np.zeros((1, 768), dtype=np.float32), chunk_ids=np.array(["other"])
    )
    embedder = sb.CachedMedCPTEmbedder(cache_path=cache_path, base_embedder=base)

    batch = embedder.embed_chunks([_make_chunk("c0", "text")], EmbeddingConfig(device="cpu"))

    assert batch.chunk_ids == ("c0",)
    assert model.call_count == 1


def test_cached_embedder_recovers_from_corrupt_cache(tmp_path: Path) -> None:
    tokenizer, model = _mock_encoder()
    base = MedCPTEmbedder(doc_tokenizer=tokenizer, doc_model=model)
    cache_path = tmp_path / "emb.npz"
    cache_path.write_bytes(b"not a numpy archive")
    embedder = sb.CachedMedCPTEmbedder(cache_path=cache_path, base_embedder=base)

    batch = embedder.embed_chunks([_make_chunk("c0", "text")], EmbeddingConfig(device="cpu"))

    assert batch.vectors.shape == (1, 768)


def test_cached_embedder_rejects_wrong_dimension(tmp_path: Path) -> None:
    tokenizer, model = _mock_encoder(hidden_dim=16)
    base = MedCPTEmbedder(doc_tokenizer=tokenizer, doc_model=model)
    embedder = sb.CachedMedCPTEmbedder(cache_path=tmp_path / "emb.npz", base_embedder=base)

    with pytest.raises(DimensionMismatchError):
        embedder.embed_chunks([_make_chunk("c0", "text")], EmbeddingConfig(device="cpu"))


def test_cached_embedder_delegates_empty_and_query() -> None:
    base = MagicMock()
    embedder = sb.CachedMedCPTEmbedder(cache_path="unused.npz", base_embedder=base)
    config = EmbeddingConfig(device="cpu")

    embedder.embed_chunks([], config)
    embedder.embed_query("a query", config)

    base.embed_chunks.assert_called_once_with([], config)
    base.embed_query.assert_called_once_with("a query", config)


# --------------------------------------------------------------------------------------
# Dataset download
# --------------------------------------------------------------------------------------


def test_download_uses_mirror_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_download(_url: str, out_dir: str) -> None:
        _write_beir_folder(Path(out_dir) / "scifact")

    util = _install_fake_beir(monkeypatch, download=MagicMock(side_effect=fake_download))

    corpus, queries, qrels = sb.download_and_load_scifact(tmp_path)

    util.download_and_unzip.assert_called_once()
    assert set(corpus) == set(_CORPUS)
    assert queries == _QUERIES
    assert qrels == _QRELS


def test_download_falls_back_to_hugging_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_beir(monkeypatch, download=MagicMock(side_effect=OSError("mirror down")))

    def fake_load_dataset(name: str, _config: str | None = None, split: str = "") -> list[Any]:
        if name == "BeIR/scifact-qrels":
            return [
                {"query-id": q, "corpus-id": d, "score": s}
                for q, targets in _QRELS.items()
                for d, s in targets.items()
            ]
        if split == "corpus":
            return [{"_id": k, **v} for k, v in _CORPUS.items()]
        return [{"_id": k, "text": v} for k, v in _QUERIES.items()]

    datasets_mod = types.ModuleType("datasets")
    datasets_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", datasets_mod)

    corpus, queries, qrels = sb.download_and_load_scifact(tmp_path)

    folder = tmp_path / "beir" / "scifact"
    assert (folder / "corpus.jsonl").is_file()
    assert (folder / "qrels" / "test.tsv").is_file()
    assert set(corpus) == set(_CORPUS)
    assert queries == _QUERIES
    assert qrels == _QRELS


# --------------------------------------------------------------------------------------
# Query embedding cache
# --------------------------------------------------------------------------------------


def test_precompute_query_embeddings_caches_and_reloads(tmp_path: Path) -> None:
    embedder = MockOfflineEmbedder()
    config = EmbeddingConfig(device="cpu")
    cache_path = tmp_path / "q" / "cache.npz"

    first = sb.precompute_query_embeddings(_QUERIES, embedder, config, cache_path)  # type: ignore[arg-type]
    assert cache_path.is_file()
    assert set(first) == set(_QUERIES)

    reloaded = sb.precompute_query_embeddings(_QUERIES, MagicMock(), config, cache_path)
    assert set(reloaded) == set(_QUERIES)
    np.testing.assert_allclose(reloaded["q1"].vector, first["q1"].vector)


def test_precompute_query_embeddings_recovers_from_corrupt_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.npz"
    cache_path.write_bytes(b"garbage")

    result = sb.precompute_query_embeddings(
        _QUERIES,
        MockOfflineEmbedder(),  # type: ignore[arg-type]
        EmbeddingConfig(device="cpu"),
        cache_path,
    )

    assert set(result) == set(_QUERIES)


# --------------------------------------------------------------------------------------
# Full benchmark run (offline)
# --------------------------------------------------------------------------------------


@pytest.fixture
def offline_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    _write_beir_folder(data_dir / "beir" / "scifact")
    _install_fake_beir(monkeypatch)
    monkeypatch.setattr(sb, "CachedMedCPTEmbedder", lambda **_kwargs: MockOfflineEmbedder())
    monkeypatch.setattr(sb, "MedCPTEmbedder", MockOfflineEmbedder)
    monkeypatch.setattr(sb, "MedCPTReranker", lambda **_kwargs: _make_mock_reranker())
    return {"data_dir": data_dir, "results_dir": tmp_path / "results"}


def test_run_scifact_benchmark_smoke_end_to_end(offline_benchmark: dict[str, Path]) -> None:
    result = sb.run_scifact_benchmark(
        data_dir=offline_benchmark["data_dir"],
        results_dir=offline_benchmark["results_dir"],
        smoke_test=True,
        smoke_test_count=2,
    )

    assert result["mode"] == "smoke"
    assert result["queries_evaluated"] == 2
    assert result["corpus_documents"] == 3
    assert result["corpus_chunks"] == 3
    assert [row["configuration"] for row in result["summary"]] == [
        "BM25 only",
        "Dense only (MedCPT + FAISS)",
        "Hybrid with RRF",
        "Hybrid + RRF + Cross-Encoder",
    ]
    saved = list(offline_benchmark["results_dir"].glob("scifact_smoke_*.json"))
    assert len(saved) == 1

    # Second run reuses the snapshot, index and query cache built by the first.
    again = sb.run_scifact_benchmark(
        data_dir=offline_benchmark["data_dir"],
        results_dir=offline_benchmark["results_dir"],
        smoke_test=True,
        smoke_test_count=2,
    )
    assert again["corpus_chunks"] == 3


def test_run_scifact_benchmark_full_mode_halts_on_low_bm25(
    offline_benchmark: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_run_configuration = sb.run_configuration

    def low_scores(*args: Any, **kwargs: Any) -> Any:
        report, duration = real_run_configuration(*args, **kwargs)
        metrics = dict(report.metrics)
        metrics["ndcg@10"] = 0.1
        return report.model_copy(update={"metrics": metrics}), duration

    monkeypatch.setattr(sb, "run_configuration", low_scores)

    with pytest.raises(RuntimeError, match="unexpectedly low"):
        sb.run_scifact_benchmark(
            data_dir=offline_benchmark["data_dir"],
            results_dir=offline_benchmark["results_dir"],
            smoke_test=False,
        )


def test_setup_scifact_index_rejects_multi_chunk_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(BiomedicalChunker, "chunk_documents", lambda *_args: [])

    with pytest.raises(ValueError, match="Sanity Check Failed"):
        sb.setup_scifact_index(tmp_path, _CORPUS)


def test_main_passes_cli_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_scifact",
            "--data-dir",
            "d",
            "--results-dir",
            "r",
            "--smoke-test",
            "--smoke-count",
            "5",
        ],
    )
    with patch.object(sb, "run_scifact_benchmark") as run:
        sb.main()

    run.assert_called_once_with(data_dir="d", results_dir="r", smoke_test=True, smoke_test_count=5)
