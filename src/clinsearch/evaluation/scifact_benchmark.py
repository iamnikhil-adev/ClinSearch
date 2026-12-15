"""BEIR SciFact retrieval evaluation benchmark suite for ClinSearch.

Executes reproducible retrieval ablation experiments across four configurations:
1. BM25 only (Okapi BM25)
2. Dense only (ncbi/MedCPT-Article-Encoder + FAISS IndexFlatIP)
3. Hybrid with RRF (Reciprocal Rank Fusion, k=60)
4. Hybrid with RRF + Cross-Encoder reranker (ncbi/MedCPT-Cross-Encoder)
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from clinsearch.data.chunking.chunker import BiomedicalChunker
from clinsearch.data.chunking.models import (
    ChunkingConfig,
    DocumentChunk,
    TitleContextStrategy,
)
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.exceptions import DimensionMismatchError
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import (
    EmbeddingBatch,
    EmbeddingConfig,
    QueryEmbedding,
)
from clinsearch.data.embeddings.protocols import EmbeddingProviderProtocol
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.indexing.models import IndexConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService
from clinsearch.evaluation.beir import (
    convert_beir_corpus_to_documents,
    convert_beir_qrels_to_dataset,
)
from clinsearch.evaluation.evaluator import RetrievalEvaluator
from clinsearch.evaluation.models import EvaluationReport, QrelsDataset, RetrievalRun
from clinsearch.reranking.medcpt_reranker import MedCPTReranker
from clinsearch.reranking.models import RerankerConfig
from clinsearch.retrieval.models import FusionStrategy, RetrievalConfig, RetrievalResult
from clinsearch.retrieval.pipeline import RetrievalPipeline

logger = logging.getLogger(__name__)


class CachedMedCPTEmbedder:
    """Wrapper around MedCPTEmbedder providing disk caching and progress reporting."""

    def __init__(
        self,
        cache_path: Path | str,
        base_embedder: MedCPTEmbedder | None = None,
    ) -> None:
        self._cache_path = Path(cache_path)
        self._base_embedder = base_embedder or MedCPTEmbedder()

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
    ) -> EmbeddingBatch:
        """Encode chunks or load precomputed embeddings from disk cache."""
        if not chunks:
            return self._base_embedder.embed_chunks(chunks, config)

        chunk_ids = tuple(c.chunk_id for c in chunks)

        # 1. Attempt cache load
        if self._cache_path.is_file():
            try:
                data = np.load(self._cache_path, allow_pickle=True)
                cached_chunk_ids = tuple(str(x) for x in data["chunk_ids"])
                cached_vectors = data["vectors"]

                if cached_chunk_ids == chunk_ids:
                    print(
                        f"  [Cache Hit] Loaded {len(cached_vectors)} chunk embeddings "
                        f"from {self._cache_path}"
                    )
                    return EmbeddingBatch(
                        chunk_ids=chunk_ids,
                        vectors=cached_vectors,
                        dimension=cached_vectors.shape[1],
                        model_id=config.document_model_id,
                        model_revision=config.document_model_revision,
                        config_fingerprint=config.fingerprint,
                        normalized=config.normalize_embeddings,
                        batch_size=config.batch_size,
                        device=config.device,
                    )
                print("  [Cache Miss] Chunk ID mismatch in cache file. Recomputing.")
            except Exception as exc:
                print(f"  [Cache Warning] Failed to load embedding cache: {exc}. Recomputing.")

        # 2. Compute embeddings with progress bar
        print(f"  [Encoding] Encoding {len(chunks)} document chunks on {config.device}...")
        texts = [c.text for c in chunks]
        batch_size = config.batch_size
        vectors_list: list[np.ndarray] = []

        # Load document encoder once
        tokenizer, model = self._base_embedder._load_document_encoder(config)
        device = self._base_embedder._get_device(config)

        import torch

        with tqdm(total=len(texts), desc="Encoding passages", unit="doc") as pbar:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=config.max_input_tokens,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.no_grad():
                    outputs = model(**encoded)
                    if config.pooling_strategy == "cls":
                        embeds = outputs[0][:, 0]
                    else:
                        mask = encoded["attention_mask"].unsqueeze(-1)
                        embeds = (outputs[0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

                    if config.normalize_embeddings:
                        embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)

                    batch_vecs = embeds.detach().cpu().to(torch.float32).numpy()
                    vectors_list.append(batch_vecs)
                pbar.update(len(batch_texts))

        all_vectors = (
            np.concatenate(vectors_list, axis=0)
            if vectors_list
            else np.empty((0, 768), dtype=np.float32)
        )

        if all_vectors.shape[1] != 768:
            raise DimensionMismatchError(
                f"Expected embedding dimension 768, got {all_vectors.shape[1]}."
            )

        # 3. Save cache atomically
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self._cache_path,
            vectors=all_vectors,
            chunk_ids=np.array(chunk_ids),
        )
        print(f"  [Cache Saved] Saved {len(all_vectors)} embeddings to {self._cache_path}")

        return EmbeddingBatch(
            chunk_ids=chunk_ids,
            vectors=all_vectors,
            dimension=all_vectors.shape[1],
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            batch_size=config.batch_size,
            device=str(device),
        )

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfig,
    ) -> QueryEmbedding:
        """Encode a search query using query encoder."""
        return self._base_embedder.embed_query(query, config)


# Check protocol conformance
_cached_embedder_check: EmbeddingProviderProtocol = CachedMedCPTEmbedder(cache_path="dummy.npz")


def download_and_load_scifact(
    data_dir: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Download and load BEIR SciFact dataset.

    Returns:
        tuple of (corpus, test_queries, test_qrels).
    """
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    beir_dir = data_dir / "beir"
    beir_dir.mkdir(parents=True, exist_ok=True)
    dataset_folder = beir_dir / "scifact"

    if not (dataset_folder / "corpus.jsonl").is_file():
        print("  [Download] Attempting BEIR SciFact download from TU Darmstadt mirror...")
        url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
        try:
            util.download_and_unzip(url, str(beir_dir))
        except Exception as exc:
            print(f"  [Download Notice] TU Darmstadt mirror unreachable ({exc}).")
            print("  [Download Notice] Fetching BEIR SciFact from Hugging Face Hub...")
            from datasets import load_dataset

            hf_corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
            hf_queries = load_dataset("BeIR/scifact", "queries", split="queries")
            hf_qrels = load_dataset("BeIR/scifact-qrels", split="test")

            dataset_folder.mkdir(parents=True, exist_ok=True)
            qrels_dir = dataset_folder / "qrels"
            qrels_dir.mkdir(parents=True, exist_ok=True)

            with open(dataset_folder / "corpus.jsonl", "w", encoding="utf-8") as f:
                for row in hf_corpus:
                    f.write(
                        json.dumps(
                            {"_id": str(row["_id"]), "title": row["title"], "text": row["text"]}
                        )
                        + "\n"
                    )

            with open(dataset_folder / "queries.jsonl", "w", encoding="utf-8") as f:
                for row in hf_queries:
                    f.write(json.dumps({"_id": str(row["_id"]), "text": row["text"]}) + "\n")

            with open(qrels_dir / "test.tsv", "w", encoding="utf-8") as f:
                f.write("query-id\tcorpus-id\tscore\n")
                for row in hf_qrels:
                    f.write(f"{row['query-id']}\t{row['corpus-id']}\t{row['score']}\n")
            print(f"  [Download Complete] Saved SciFact BEIR artifacts to {dataset_folder}")
    else:
        print(f"  [Dataset] Found existing BEIR SciFact dataset at {dataset_folder}")

    corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_folder)).load(split="test")
    # Cast qrels to int values
    int_qrels: dict[str, dict[str, int]] = {
        str(qid): {str(tid): int(score) for tid, score in targets.items()}
        for qid, targets in qrels.items()
    }
    str_queries = {str(k): str(v) for k, v in queries.items()}
    return corpus, str_queries, int_qrels


def setup_scifact_index(
    data_dir: Path,
    corpus_dict: dict[str, dict[str, str]],
) -> tuple[DocumentCorpus, Path, int]:
    """Populate canonical DocumentCorpus, create verified snapshot, and build hybrid index."""
    scifact_dir = data_dir / "scifact"
    corpus_dir = scifact_dir / "corpus"
    index_dir = scifact_dir / "index"
    cache_path = scifact_dir / "embeddings_cache.npz"

    # 1. Canonical DocumentCorpus
    corpus = DocumentCorpus(corpus_dir=corpus_dir)
    if len(corpus) == 0:
        print(f"  [Corpus] Ingesting {len(corpus_dict)} BEIR abstracts into canonical corpus...")
        documents = convert_beir_corpus_to_documents(corpus_dict, source="scifact")
        batch_res = corpus.add_batch(documents, exist_ok=True)
        print(f"  [Corpus] Ingested {len(batch_res.added)} documents.")

    snapshot_id = "scifact_snap_v1"
    try:
        manifest = corpus.get_snapshot(snapshot_id)
        print(f"  [Snapshot] Reusing existing verified snapshot '{snapshot_id}'")
    except Exception:
        print(f"  [Snapshot] Creating verified corpus snapshot '{snapshot_id}'...")
        manifest = corpus.create_snapshot(snapshot_id=snapshot_id)

    # 2. Chunker validation: ensure exactly 1 chunk per abstract
    chunker_config = ChunkingConfig(
        title_strategy=TitleContextStrategy.PREPEND,
        min_chars=50,
        target_chars=5000,
        max_chars=10000,
    )
    chunker = BiomedicalChunker(config=chunker_config)

    # Verify chunk count matches document count across snapshot documents
    snapshot_docs = [corpus.get(e.document_id) for e in manifest.documents]
    chunks = tuple(chunker.chunk_documents(snapshot_docs))

    doc_count = len(manifest.documents)
    chunk_count = len(chunks)
    print(f"  [Sanity Check] Documents: {doc_count}, Chunks: {chunk_count}")
    if chunk_count != doc_count:
        raise ValueError(
            f"Sanity Check Failed: chunk count ({chunk_count}) != document count ({doc_count}). "
            "Abstract splitting must be resolved."
        )

    # 3. Persistent hybrid index build
    index_id = "scifact_v1"
    target_index_path = index_dir / index_id
    if not (target_index_path / "manifest.json").is_file():
        print(f"  [Index] Building persistent hybrid index '{index_id}' on CPU...")
        cached_embedder = CachedMedCPTEmbedder(cache_path=cache_path)
        embedding_config = EmbeddingConfig(
            device="cpu",
            batch_size=32,
        )
        build_persistent_index(
            corpus=corpus,
            snapshot_id=snapshot_id,
            output_dir=index_dir,
            index_id=index_id,
            embedder=cached_embedder,
            chunker=chunker,
            config=IndexConfig(),
            embedding_config=embedding_config,
            overwrite=True,
        )
        print(f"  [Index] Hybrid index built successfully at {target_index_path}")
    else:
        print(f"  [Index] Found existing index '{index_id}' at {target_index_path}")

    return corpus, index_dir, chunk_count


def precompute_query_embeddings(
    queries: dict[str, str],
    embedder: MedCPTEmbedder,
    config: EmbeddingConfig,
    cache_path: Path,
) -> dict[str, QueryEmbedding]:
    """Precompute and cache MedCPT query embeddings for test queries."""
    cached_queries: dict[str, QueryEmbedding] = {}

    if cache_path.is_file():
        try:
            data = np.load(cache_path, allow_pickle=True)
            qids = tuple(str(x) for x in data["query_ids"])
            qtexts = tuple(str(x) for x in data["query_texts"])
            qvecs = data["vectors"]
            if len(qids) == len(queries) and set(qids) == set(queries.keys()):
                for qid, qtext, vec in zip(qids, qtexts, qvecs, strict=True):
                    cached_queries[qid] = QueryEmbedding(
                        query_text=qtext,
                        vector=vec,
                        dimension=vec.shape[0],
                        model_id=config.query_model_id,
                        model_revision=config.query_model_revision,
                        config_fingerprint=config.fingerprint,
                        normalized=config.normalize_embeddings,
                        device=config.device,
                    )
                print(f"  [Query Cache] Loaded {len(cached_queries)} query embeddings from cache.")
                return cached_queries
        except Exception as exc:
            print(f"  [Query Cache Warning] Cache load failed ({exc}). Recomputing.")

    print(f"  [Query Encoding] Encoding {len(queries)} queries with MedCPT Query Encoder on CPU...")
    qids_list = list(queries.keys())
    vectors_list: list[np.ndarray] = []
    qtexts_list: list[str] = []

    for qid in tqdm(qids_list, desc="Encoding queries", unit="q"):
        qtext = queries[qid]
        q_emb = embedder.embed_query(qtext, config=config)
        cached_queries[qid] = q_emb
        vectors_list.append(q_emb.vector)
        qtexts_list.append(qtext)

    all_vecs = np.stack(vectors_list, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        query_ids=np.array(qids_list),
        query_texts=np.array(qtexts_list),
        vectors=all_vecs,
    )
    print(f"  [Query Cache] Saved {len(cached_queries)} query embeddings to {cache_path}")
    return cached_queries


def run_configuration(
    pipeline: RetrievalPipeline,
    dense_index: Any,
    lexical_index: Any,
    manifest: Any,
    query_embeddings: dict[str, QueryEmbedding],
    qrels_dataset: QrelsDataset,
    config_name: str,
    top_k: int = 100,
) -> tuple[EvaluationReport, float]:
    """Execute a single retrieval configuration across all queries and evaluate."""
    query_ids = list(query_embeddings.keys())
    results: list[RetrievalResult] = []
    t_start = time.perf_counter()

    for qid in tqdm(query_ids, desc=f"Running {config_name}", unit="q"):
        q_emb = query_embeddings[qid]
        res = pipeline.retrieve(
            query_id=qid,
            query=q_emb,
            dense_index=dense_index,
            lexical_index=lexical_index,
            manifest=manifest,
            top_k=top_k,
        )
        results.append(res)

    duration = time.perf_counter() - t_start

    run = RetrievalRun(
        run_id=f"scifact_{config_name.lower().replace(' ', '_')}",
        dataset_id=qrels_dataset.dataset_id,
        results=tuple(results),
    )

    evaluator = RetrievalEvaluator(k_values=(10, 100))
    report = evaluator.evaluate_run(run=run, qrels=qrels_dataset, projection_mode="document")
    return report, duration


def run_scifact_benchmark(
    data_dir: Path | str = "data",
    results_dir: Path | str = "results",
    smoke_test: bool = False,
    smoke_test_count: int = 20,
) -> dict[str, Any]:
    """Run full BEIR SciFact benchmark or smoke test across the 4 configurations.

    Configurations:
      1. BM25 only
      2. Dense only (MedCPT + FAISS)
      3. Hybrid with RRF
      4. Hybrid with RRF + cross-encoder reranker
    """
    data_path = Path(data_dir).resolve()
    results_path = Path(results_dir).resolve()
    results_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    if smoke_test:
        mode_desc = f"SMOKE TEST ({smoke_test_count} queries)"
    else:
        mode_desc = "FULL EVALUATION (300 queries)"
    print(f"  Mode: {mode_desc}")
    print(f"  Hardware: {platform.processor() or 'CPU'} | Threads: {platform.machine()}")
    print("=" * 70)

    # 1. Download and load SciFact
    corpus_dict, queries, qrels = download_and_load_scifact(data_path)
    print(
        f"  [Data Summary] Corpus docs: {len(corpus_dict)}, "
        f"Queries: {len(queries)}, Qrels: {len(qrels)}"
    )

    # Sanity check: Filter qrels strictly to queries under test
    test_qrels = {qid: qrels[qid] for qid in queries if qid in qrels}
    print(f"  [Qrels Verified] Test queries with qrels: {len(test_qrels)}")

    # 2. Build corpus and index
    corpus, index_dir, chunk_count = setup_scifact_index(data_path, corpus_dict)

    # 3. Load index artifacts and resolver
    repo = IndexRepository(base_path=index_dir)
    dense_index, lexical_index, manifest, resolver = repo.load_with_resolver("scifact_v1")
    index_service = HybridIndexService(repository=repo)

    # Sanity check: Ensure query encoder != article encoder
    embedding_config = EmbeddingConfig(device="cpu")
    print(f"  [Sanity Check] Article Encoder Model ID: '{embedding_config.document_model_id}'")
    print(f"  [Sanity Check] Query Encoder Model ID:   '{embedding_config.query_model_id}'")
    assert embedding_config.document_model_id != embedding_config.query_model_id
    assert "Article" in embedding_config.document_model_id
    assert "Query" in embedding_config.query_model_id

    # 4. Filter queries if smoke test
    target_queries = dict(list(queries.items())[:smoke_test_count]) if smoke_test else queries
    target_qrels = {qid: test_qrels[qid] for qid in target_queries if qid in test_qrels}

    qrels_dataset = convert_beir_qrels_to_dataset(
        dataset_id="scifact",
        qrels=target_qrels,
        version="1.0.0",
    )

    # 5. Precompute query embeddings
    embedder = MedCPTEmbedder()
    query_cache_path = data_path / "scifact" / "query_embeddings_cache.npz"
    query_embeddings = precompute_query_embeddings(
        queries=target_queries,
        embedder=embedder,
        config=embedding_config,
        cache_path=query_cache_path,
    )

    # 6. Instantiate Cross-Encoder Reranker
    reranker = MedCPTReranker(
        config=RerankerConfig(
            model_id="ncbi/MedCPT-Cross-Encoder",
            device="cpu",
            batch_size=32,
        )
    )

    # 7. Define the 4 configurations
    configs = [
        (
            "BM25 only",
            RetrievalConfig(
                dense_top_k=100,
                lexical_top_k=100,
                fusion_top_k=100,
                final_top_k=100,
                fusion_strategy=FusionStrategy.LEXICAL_ONLY,
                use_reranker=False,
            ),
            None,
        ),
        (
            "Dense only (MedCPT + FAISS)",
            RetrievalConfig(
                dense_top_k=100,
                lexical_top_k=100,
                fusion_top_k=100,
                final_top_k=100,
                fusion_strategy=FusionStrategy.DENSE_ONLY,
                use_reranker=False,
            ),
            None,
        ),
        (
            "Hybrid with RRF",
            RetrievalConfig(
                dense_top_k=100,
                lexical_top_k=100,
                fusion_top_k=100,
                final_top_k=100,
                fusion_strategy=FusionStrategy.HYBRID_RRF,
                rrf_k=60,
                use_reranker=False,
            ),
            None,
        ),
        (
            "Hybrid + RRF + Cross-Encoder",
            RetrievalConfig(
                dense_top_k=100,
                lexical_top_k=100,
                fusion_top_k=100,
                rerank_top_k=100,
                final_top_k=100,
                fusion_strategy=FusionStrategy.HYBRID_RRF,
                rrf_k=60,
                use_reranker=True,
            ),
            reranker,
        ),
    ]

    reports: dict[str, EvaluationReport] = {}
    timings: dict[str, float] = {}

    for config_name, ret_config, active_reranker in configs:
        print(f"\n--- Running Configuration: {config_name} ---")
        pipeline = RetrievalPipeline(
            index_service=index_service,
            resolver=resolver,
            config=ret_config,
            reranker=active_reranker,
        )

        report, duration = run_configuration(
            pipeline=pipeline,
            dense_index=dense_index,
            lexical_index=lexical_index,
            manifest=manifest,
            query_embeddings=query_embeddings,
            qrels_dataset=qrels_dataset,
            config_name=config_name,
            top_k=100,
        )
        reports[config_name] = report
        timings[config_name] = duration

        ndcg10 = report.metrics.get("ndcg@10", 0.0)
        rec100 = report.metrics.get("recall@100", 0.0)
        mrr10 = report.metrics.get("mrr@10", 0.0)
        print(
            f"  Finished {config_name} in {duration:.1f}s | "
            f"nDCG@10: {ndcg10:.4f}, Recall@100: {rec100:.4f}, MRR@10: {mrr10:.4f}"
        )

        # Sanity check: Check BM25 nDCG@10
        if config_name == "BM25 only":
            print(f"  [Sanity Check] BM25 nDCG@10 is {ndcg10:.4f}")
            if ndcg10 < 0.45:
                print(
                    f"  [WARNING] BM25 nDCG@10 ({ndcg10:.4f}) is lower than typical "
                    "SciFact values (~0.65). Halting for inspection.",
                    file=sys.stderr,
                )
                if not smoke_test:
                    raise RuntimeError(f"BM25 nDCG@10 {ndcg10:.4f} is unexpectedly low.")

    # 8. Print final ablation table
    print("\n" + "=" * 78)
    print("  FINAL SCIFACT ABLATION TABLE")
    print("=" * 78)
    header = (
        f"{'Configuration':<34} | {'nDCG@10':<9} | "
        f"{'Recall@100':<11} | {'MRR@10':<8} | {'Latency':<8}"
    )
    print(header)
    print("-" * 78)

    ablation_summary: list[dict[str, Any]] = []
    for config_name, _, _ in configs:
        rep = reports[config_name]
        m = rep.metrics
        dur = timings[config_name]
        latency_per_q = (dur / len(target_queries)) * 1000.0
        row = {
            "configuration": config_name,
            "ndcg@10": round(m.get("ndcg@10", 0.0), 4),
            "recall@100": round(m.get("recall@100", 0.0), 4),
            "mrr@10": round(m.get("mrr@10", 0.0), 4),
            "total_latency_s": round(dur, 2),
            "latency_ms_per_query": round(latency_per_q, 1),
        }
        ablation_summary.append(row)
        print(
            f"{config_name:<34} | "
            f"{row['ndcg@10']:<9.4f} | "
            f"{row['recall@100']:<11.4f} | "
            f"{row['mrr@10']:<8.4f} | "
            f"{dur:<7.1f}s"
        )
    print("=" * 78)

    # 9. Save JSON results
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode_str = "smoke" if smoke_test else "full"
    results_filename = f"scifact_{mode_str}_{timestamp}.json"
    results_file = results_path / results_filename

    serialized_data = {
        "benchmark": "BEIR/SciFact",
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": mode_str,
        "queries_evaluated": len(target_queries),
        "corpus_documents": len(corpus_dict),
        "corpus_chunks": chunk_count,
        "hardware": {
            "device": "cpu",
            "processor": platform.processor(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "summary": ablation_summary,
        "per_configuration_reports": {
            k: v.model_dump(mode="json") for k, v in reports.items()
        },
    }

    results_file.write_text(json.dumps(serialized_data, indent=2), encoding="utf-8")
    print(f"\n  [Results Saved] Detailed results saved to: {results_file}")

    return serialized_data


def main() -> None:
    """CLI entry point for scripts/eval_scifact.py."""
    parser = argparse.ArgumentParser(description="Evaluate ClinSearch on BEIR SciFact.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root directory for dataset, corpus, and index (default: data).",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to save benchmark results (default: results).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run smoke test on 20 queries first.",
    )
    parser.add_argument(
        "--smoke-count",
        type=int,
        default=20,
        help="Number of queries for smoke test (default: 20).",
    )
    args = parser.parse_args()

    run_scifact_benchmark(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        smoke_test=args.smoke_test,
        smoke_test_count=args.smoke_count,
    )


if __name__ == "__main__":
    main()
