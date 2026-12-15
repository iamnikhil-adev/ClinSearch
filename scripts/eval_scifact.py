#!/usr/bin/env python3
"""ClinSearch — BEIR SciFact Evaluation Benchmark Suite.

Executes reproducible retrieval ablation experiments across four configurations:
1. BM25 only (Okapi BM25)
2. Dense only (ncbi/MedCPT-Article-Encoder + FAISS IndexFlatIP)
3. Hybrid with RRF (Reciprocal Rank Fusion, k=60)
4. Hybrid with RRF + Cross-Encoder reranker (ncbi/MedCPT-Cross-Encoder, top-30 candidates)

Supports:
- Smoke test mode on a ~520-doc subset (20 queries' relevant docs + 500 random docs)
- Incremental embedding cache in data/scifact/emb_cache/ saving every 500 docs
- Resumable reranker checkpointing every 25 queries
- Exact TREC evaluation metrics (nDCG@10, Recall@100, MRR@10)
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import platform
import random
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from clinsearch.data.chunking.chunker import BiomedicalChunker
from clinsearch.data.chunking.models import (
    ChunkingConfig,
    DocumentChunk,
    TitleContextStrategy,
)
from clinsearch.data.corpus.repository import DocumentCorpus
from clinsearch.data.embeddings.medcpt import MedCPTEmbedder
from clinsearch.data.embeddings.models import (
    EmbeddingBatch,
    EmbeddingConfig,
    QueryEmbedding,
)
from clinsearch.data.indexing.builder import build_persistent_index
from clinsearch.data.indexing.models import IndexConfig
from clinsearch.data.indexing.persistence import IndexRepository
from clinsearch.data.indexing.service import HybridIndexService
from clinsearch.evaluation.beir import (
    convert_beir_corpus_to_documents,
    convert_beir_qrels_to_dataset,
)
from clinsearch.evaluation.evaluator import RetrievalEvaluator
from clinsearch.evaluation.models import EvaluationReport, RetrievalRun
from clinsearch.reranking.medcpt_reranker import MedCPTReranker
from clinsearch.reranking.models import RerankerConfig
from clinsearch.retrieval.models import (
    FusedCandidate,
    FusionStrategy,
    RerankedCandidate,
    RetrievalConfig,
    RetrievalResult,
)
from clinsearch.retrieval.pipeline import RetrievalPipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Incremental Document-ID Embedding Cache
# ---------------------------------------------------------------------------


class IncrementalEmbeddingCache:
    """Manages document-level embeddings with disk checkpointing every N docs."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, np.ndarray] = {}
        self._load_existing_checkpoints()

    def _load_existing_checkpoints(self) -> None:
        npz_files = sorted(glob.glob(str(self.cache_dir / "*.npz")))
        for fpath in npz_files:
            try:
                data = np.load(fpath, allow_pickle=True)
                doc_ids = [str(x) for x in data["doc_ids"]]
                vectors = data["vectors"]
                for did, vec in zip(doc_ids, vectors, strict=True):
                    self.cache[did] = vec
            except Exception as exc:
                print(f"  [Cache Warning] Failed to load checkpoint {fpath}: {exc}", flush=True)
        if self.cache:
            print(
                f"  [Cache Loaded] Loaded {len(self.cache)} document vectors from {self.cache_dir}",
                flush=True,
            )

    def save_checkpoint(self, new_items: dict[str, np.ndarray], prefix: str = "ckpt") -> None:
        if not new_items:
            return
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_file = self.cache_dir / f"{prefix}_{timestamp}_{len(new_items)}.npz"
        doc_ids = np.array(list(new_items.keys()))
        vectors = np.stack(list(new_items.values()), axis=0)
        np.savez_compressed(out_file, doc_ids=doc_ids, vectors=vectors)
        print(f"  [Cache Saved] Checkpointed {len(new_items)} vectors to {out_file}", flush=True)

    def get_batch(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
        save_interval: int = 500,
    ) -> EmbeddingBatch:
        """Encode missing chunks in batches of 32, checkpointing every save_interval docs."""
        missing_chunks: list[DocumentChunk] = []
        for c in chunks:
            if c.document_id not in self.cache:
                missing_chunks.append(c)

        if missing_chunks:
            print(
                f"  [Encoding] Need to encode {len(missing_chunks)} documents "
                f"({len(self.cache)} cached) on {config.device} (batch={config.batch_size})...",
                flush=True,
            )
            device = torch.device(config.device)
            tokenizer = AutoTokenizer.from_pretrained(
                config.document_model_id,
                revision=config.document_model_revision,
            )
            model = AutoModel.from_pretrained(
                config.document_model_id,
                revision=config.document_model_revision,
            )
            model.to(device)
            model.eval()

            batch_size = config.batch_size
            recent_new: dict[str, np.ndarray] = {}

            t_enc_start = time.perf_counter()
            with tqdm(total=len(missing_chunks), desc="Encoding passages", unit="doc") as pbar:
                for batch_idx, idx in enumerate(range(0, len(missing_chunks), batch_size)):
                    batch = missing_chunks[idx : idx + batch_size]
                    texts = [c.text for c in batch]
                    encoded = tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=config.max_input_tokens,
                        return_tensors="pt",
                    )
                    encoded = {k: v.to(device) for k, v in encoded.items()}

                    with torch.inference_mode():
                        outputs = model(**encoded)
                        if config.pooling_strategy == "cls":
                            embeds = outputs[0][:, 0]
                        else:
                            mask = encoded["attention_mask"].unsqueeze(-1)
                            embeds = (outputs[0] * mask).sum(dim=1) / mask.sum(dim=1).clamp(
                                min=1e-9
                            )

                        if config.normalize_embeddings:
                            embeds = torch.nn.functional.normalize(embeds, p=2, dim=1)

                        vecs = embeds.detach().cpu().to(torch.float32).numpy()

                    for c, v in zip(batch, vecs, strict=True):
                        self.cache[c.document_id] = v
                        recent_new[c.document_id] = v

                    pbar.update(len(batch))

                    if batch_idx == 4:
                        elapsed = time.perf_counter() - t_enc_start
                        docs_done = min(5 * batch_size, len(missing_chunks))
                        speed = docs_done / elapsed if elapsed > 0 else 0.0
                        print(
                            f"\n  [Throughput Check] Processed first 5 batches "
                            f"({docs_done} docs in {elapsed:.2f}s) -> {speed:.2f} docs/sec "
                            f"| Threads: {torch.get_num_threads()}",
                            flush=True,
                        )

                    if len(recent_new) >= save_interval:
                        self.save_checkpoint(recent_new, prefix="chunk")
                        recent_new = {}

            if recent_new:
                self.save_checkpoint(recent_new, prefix="chunk_final")

        all_vectors = np.stack([self.cache[c.document_id] for c in chunks], axis=0)
        chunk_ids = tuple(c.chunk_id for c in chunks)

        return EmbeddingBatch(
            chunk_ids=chunk_ids,
            vectors=all_vectors,
            dimension=all_vectors.shape[1],
            model_id=config.document_model_id,
            model_revision=config.document_model_revision,
            config_fingerprint=config.fingerprint,
            normalized=config.normalize_embeddings,
            batch_size=config.batch_size,
            device=config.device,
        )


class CachedEmbedderProvider:
    """EmbeddingProviderProtocol adapter that delegates to IncrementalEmbeddingCache."""

    def __init__(self, cache_manager: IncrementalEmbeddingCache) -> None:
        self.cache_manager = cache_manager
        self.base_embedder = MedCPTEmbedder()

    def embed_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        config: EmbeddingConfig,
    ) -> EmbeddingBatch:
        return self.cache_manager.get_batch(chunks, config)

    def embed_query(
        self,
        query: str,
        config: EmbeddingConfig,
    ) -> QueryEmbedding:
        return self.base_embedder.embed_query(query, config)


# ---------------------------------------------------------------------------
# 2. Data Loading & Subset Selection
# ---------------------------------------------------------------------------


def download_and_load_scifact(
    data_dir: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Download BEIR SciFact (TU Darmstadt or HuggingFace mirror fallback)."""
    beir_dir = data_dir / "beir"
    beir_dir.mkdir(parents=True, exist_ok=True)
    dataset_folder = beir_dir / "scifact"

    if not (dataset_folder / "corpus.jsonl").is_file():
        print("  [Download] Downloading BEIR SciFact from TU Darmstadt mirror...", flush=True)
        try:
            from beir import util

            url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
            util.download_and_unzip(url, str(beir_dir))
        except Exception as exc:
            print(f"  [Download Notice] TU Darmstadt unreachable ({exc}).", flush=True)
            print("  [Download Notice] Fetching BEIR SciFact from Hugging Face Hub...", flush=True)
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
            print(f"  [Download Complete] Saved BEIR artifacts to {dataset_folder}", flush=True)
    else:
        print(f"  [Dataset] Found existing BEIR SciFact dataset at {dataset_folder}", flush=True)

    from beir.datasets.data_loader import GenericDataLoader

    corpus, queries, qrels = GenericDataLoader(data_folder=str(dataset_folder)).load(split="test")
    int_qrels: dict[str, dict[str, int]] = {
        str(qid): {str(tid): int(score) for tid, score in targets.items()}
        for qid, targets in qrels.items()
    }
    str_queries = {str(k): str(v) for k, v in queries.items()}
    return corpus, str_queries, int_qrels


def select_smoke_test_subset(
    corpus: dict[str, dict[str, str]],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    smoke_query_count: int = 20,
    seed: int = 42,
) -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
    """Select ~520 docs: all docs relevant to the 20 smoke queries + 500 random others."""
    sorted_qids = sorted(queries.keys(), key=str)[:smoke_query_count]
    smoke_queries = {qid: queries[qid] for qid in sorted_qids}
    smoke_qrels = {qid: qrels[qid] for qid in sorted_qids if qid in qrels}

    relevant_doc_ids: set[str] = set()
    for targets in smoke_qrels.values():
        for doc_id, score in targets.items():
            if score > 0:
                relevant_doc_ids.add(doc_id)

    remaining_doc_ids = sorted(set(corpus.keys()) - relevant_doc_ids)
    rng = random.Random(seed)
    sampled_500 = set(rng.sample(remaining_doc_ids, min(500, len(remaining_doc_ids))))

    subset_doc_ids = sorted(relevant_doc_ids | sampled_500)
    subset_corpus = {did: corpus[did] for did in subset_doc_ids if did in corpus}

    print(
        f"  [Subset Selected] Smoke queries: {len(smoke_queries)}, "
        f"Relevant docs: {len(relevant_doc_ids)}, Random docs: {len(sampled_500)}, "
        f"Total subset docs: {len(subset_corpus)}",
        flush=True,
    )
    return subset_corpus, smoke_queries, smoke_qrels


# ---------------------------------------------------------------------------
# 3. Corpus & Persistent Index Builder
# ---------------------------------------------------------------------------


def build_scifact_hybrid_index(
    corpus_dict: dict[str, dict[str, str]],
    work_dir: Path,
    index_id: str,
    snapshot_id: str,
    cache_manager: IncrementalEmbeddingCache,
    max_token_length: int = 256,
) -> tuple[DocumentCorpus, Path, int]:
    """Build and verify a persistent hybrid index."""
    corpus_dir = work_dir / "corpus"
    index_dir = work_dir / "index"

    corpus = DocumentCorpus(corpus_dir=corpus_dir)
    if len(corpus) == 0:
        print(
            f"  [Corpus] Ingesting {len(corpus_dict)} abstracts into DocumentCorpus...",
            flush=True,
        )
        docs = convert_beir_corpus_to_documents(corpus_dict, source="scifact")
        corpus.add_batch(docs, exist_ok=True)
        print(f"  [Corpus] Ingested {len(corpus)} canonical documents.", flush=True)

    try:
        manifest = corpus.get_snapshot(snapshot_id)
        print(f"  [Snapshot] Loaded snapshot '{snapshot_id}'", flush=True)
    except Exception:
        print(f"  [Snapshot] Creating verified snapshot '{snapshot_id}'...", flush=True)
        manifest = corpus.create_snapshot(snapshot_id=snapshot_id)

    # Chunker configuration: enforce single chunk per abstract
    chunker = BiomedicalChunker(
        config=ChunkingConfig(
            title_strategy=TitleContextStrategy.PREPEND,
            min_chars=50,
            target_chars=5000,
            max_chars=10000,
        )
    )

    snapshot_docs = [corpus.get(e.document_id) for e in manifest.documents]
    chunks = tuple(chunker.chunk_documents(snapshot_docs))

    # Sanity check: chunk count == document count
    print(
        f"  [Sanity Check] Documents: {len(manifest.documents)}, Chunks: {len(chunks)}",
        flush=True,
    )
    if len(chunks) != len(manifest.documents):
        raise ValueError(
            f"Sanity Check Failed: Chunks ({len(chunks)}) != docs ({len(manifest.documents)})."
        )

    target_index = index_dir / index_id
    if not (target_index / "manifest.json").is_file():
        print(f"  [Index] Building hybrid index '{index_id}' on CPU...", flush=True)
        cached_embedder = CachedEmbedderProvider(cache_manager)
        embedding_config = EmbeddingConfig(
            device="cpu",
            batch_size=32,
            max_input_tokens=max_token_length,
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
        print(f"  [Index Built] Successfully persisted to {target_index}", flush=True)
    else:
        print(f"  [Index Found] Reusing existing index at {target_index}", flush=True)

    return corpus, index_dir, len(chunks)


# ---------------------------------------------------------------------------
# 4. Reranker Throughput & Execution
# ---------------------------------------------------------------------------


def measure_reranker_throughput(
    reranker: MedCPTReranker,
    candidate_pairs: list[list[str]],
    batch_size: int = 16,
) -> float:
    """Measure cross-encoder throughput (pairs/sec) over 5 batches."""
    print("  [Reranker Probe] Measuring reranker speed on 5 batches...", flush=True)
    sample_pairs = candidate_pairs[: batch_size * 5]
    if len(sample_pairs) < batch_size * 5:
        # Repeat to ensure 5 full batches
        sample_pairs = (sample_pairs * (batch_size * 5 // len(sample_pairs) + 1))[
            : batch_size * 5
        ]

    reranker._ensure_initialized()
    tokenizer = reranker._tokenizer
    model = reranker._model
    device = reranker._config.device

    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(sample_pairs), batch_size):
            batch = sample_pairs[i : i + batch_size]
            encoded = tokenizer(
                batch,
                truncation=True,
                max_length=reranker._config.max_length,
                padding=True,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            _ = model(**encoded)

    elapsed = time.perf_counter() - t0
    pairs_sec = len(sample_pairs) / elapsed
    print(
        f"  [Reranker Probe] 5 batches ({len(sample_pairs)} pairs) took {elapsed:.2f}s "
        f"-> Throughput: {pairs_sec:.2f} pairs/sec",
        flush=True,
    )
    return pairs_sec


def run_configuration_4_with_checkpoints(
    fused_results: list[RetrievalResult],
    reranker: MedCPTReranker,
    resolver: Any,
    checkpoint_file: Path,
    rerank_top_k: int = 30,
    checkpoint_interval: int = 25,
) -> list[RetrievalResult]:
    """Execute config 4 reranking with checkpointing every 25 queries."""
    completed_results: dict[str, RetrievalResult] = {}
    if checkpoint_file.is_file():
        try:
            data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            for item in data.get("completed_results", []):
                res = RetrievalResult.model_validate(item)
                completed_results[res.query_id] = res
            print(
                f"  [Reranker Resumed] Loaded {len(completed_results)} queries "
                f"from {checkpoint_file.name}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [Checkpoint Warning] Could not load checkpoint ({exc}).", flush=True)

    final_results: list[RetrievalResult] = []

    with tqdm(total=len(fused_results), desc="Config 4 Reranking (top-30)", unit="q") as pbar:
        for _idx, base_res in enumerate(fused_results):
            qid = base_res.query_id
            if qid in completed_results:
                final_results.append(completed_results[qid])
                pbar.update(1)
                continue

            fused_candidates = base_res.candidates
            to_rerank = fused_candidates[:rerank_top_k]
            chunk_ids = [c.chunk_id for c in to_rerank]
            records = resolver.resolve(chunk_ids)
            chunk_texts = {cid: records[cid].text for cid in chunk_ids}

            t0 = time.perf_counter()
            reranked_top = reranker.rerank(
                query_text=base_res.query_text,
                candidates=to_rerank,  # type: ignore[arg-type]
                chunk_texts=chunk_texts,
                top_k=rerank_top_k,
            )
            rerank_latency = (time.perf_counter() - t0) * 1000.0

            # Tail candidates (31..100) retain RRF ordering
            tail = fused_candidates[rerank_top_k:100]
            combined_candidates: list[RerankedCandidate | FusedCandidate] = list(reranked_top)
            combined_candidates.extend(tail)

            latencies = dict(base_res.stage_latencies_ms)
            latencies["rerank_latency_ms"] = rerank_latency
            latencies["total_latency_ms"] = (
                latencies.get("total_latency_ms", 0.0) + rerank_latency
            )

            new_res = RetrievalResult(
                query_id=base_res.query_id,
                query_text=base_res.query_text,
                query_config_fingerprint=base_res.query_config_fingerprint,
                index_id=base_res.index_id,
                fusion_strategy=base_res.fusion_strategy,
                reranker_model_id=reranker.model_id,
                reranker_model_revision=reranker.model_revision,
                reranker_config_fingerprint=reranker.config_fingerprint,
                candidates=tuple(combined_candidates),
                stage_latencies_ms=latencies,
                created_at=datetime.now(UTC),
            )
            final_results.append(new_res)
            completed_results[qid] = new_res
            pbar.update(1)

            if len(completed_results) % checkpoint_interval == 0:
                checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_file.write_text(
                    json.dumps(
                        {
                            "completed_count": len(completed_results),
                            "completed_results": [
                                r.model_dump(mode="json") for r in completed_results.values()
                            ],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    # Save final checkpoint
    checkpoint_file.write_text(
        json.dumps(
            {
                "completed_count": len(completed_results),
                "completed_results": [
                    r.model_dump(mode="json") for r in completed_results.values()
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return final_results


# ---------------------------------------------------------------------------
# 5. Core Benchmark Orchestration
# ---------------------------------------------------------------------------


def run_benchmark(
    data_dir: Path | str = "data",
    results_dir: Path | str = "results",
    smoke_test: bool = True,
    smoke_query_count: int = 20,
    max_token_length: int = 256,
    stage: str = "all",
    subset_queries: int | None = None,
) -> dict[str, Any]:
    """Execute BEIR SciFact benchmark pipeline."""
    data_path = Path(data_dir).resolve()
    results_path = Path(results_dir).resolve()
    results_path.mkdir(parents=True, exist_ok=True)

    print("=" * 88, flush=True)
    print("  ClinSearch — BEIR SciFact Retrieval Evaluation Benchmark", flush=True)
    if smoke_test:
        mode_str = f"SMOKE TEST ({smoke_query_count} queries on ~520-doc subset)"
    else:
        mode_str = f"FULL EVALUATION (300 queries on 5,183 docs) [Stage {stage}]"
    print(f"  Mode: {mode_str}", flush=True)
    hw = platform.processor() or "CPU"
    print(f"  Hardware: {hw} | Threads: {torch.get_num_threads()}", flush=True)
    print(f"  Max Abstract Token Length: {max_token_length}", flush=True)
    if subset_queries:
        print(f"  Query Subset: {subset_queries} queries (seed 42)", flush=True)
    print("=" * 88, flush=True)

    # 1. Download & load raw BEIR data
    full_corpus, full_queries, full_qrels = download_and_load_scifact(data_path)

    # 2. Select corpus and queries
    if smoke_test:
        corpus_dict, queries, qrels = select_smoke_test_subset(
            full_corpus, full_queries, full_qrels, smoke_query_count=smoke_query_count
        )
        work_dir = data_path / "scifact_smoke"
        index_id = "scifact_smoke_v1"
        snapshot_id = "scifact_smoke_snap_v1"
    else:
        corpus_dict = full_corpus
        queries = full_queries
        qrels = full_qrels
        work_dir = data_path / "scifact_full"
        index_id = "scifact_full_v1"
        snapshot_id = "scifact_full_snap_v1"

    # Shared embedding cache across smoke and full runs
    emb_cache = IncrementalEmbeddingCache(data_path / "scifact" / "emb_cache")

    # 3. Build corpus and index
    corpus, index_dir, chunk_count = build_scifact_hybrid_index(
        corpus_dict=corpus_dict,
        work_dir=work_dir,
        index_id=index_id,
        snapshot_id=snapshot_id,
        cache_manager=emb_cache,
        max_token_length=max_token_length,
    )

    # 4. Load index structures & resolver
    repo = IndexRepository(base_path=index_dir)
    dense_index, lexical_index, manifest, resolver = repo.load_with_resolver(index_id)
    index_service = HybridIndexService(repository=repo)

    # 5. Build QrelsDataset
    qrels_dataset = convert_beir_qrels_to_dataset(
        dataset_id="scifact",
        qrels=qrels,
        version="1.0.0",
    )

    # 6. Precompute query embeddings (MedCPT Query Encoder)
    print(
        f"  [Query Encoding] Encoding {len(queries)} queries with MedCPT Query Encoder...",
        flush=True,
    )
    query_config = EmbeddingConfig(device="cpu", max_input_tokens=max_token_length)
    medcpt = MedCPTEmbedder()
    query_embeddings: dict[str, QueryEmbedding] = {}
    for qid in tqdm(sorted(queries.keys(), key=str), desc="Query Embeddings", unit="q"):
        query_embeddings[qid] = medcpt.embed_query(queries[qid], config=query_config)

    # 7. Run Configurations 1 to 3
    configs_1_to_3 = [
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
        ),
    ]

    reports: dict[str, EvaluationReport] = {}
    timings: dict[str, float] = {}
    fused_results_for_config_4: list[RetrievalResult] = []

    evaluator = RetrievalEvaluator(k_values=(10, 100))

    for cfg_name, r_config in configs_1_to_3:
        print(f"\n--- Running: {cfg_name} ---", flush=True)
        pipeline = RetrievalPipeline(
            index_service=index_service,
            resolver=resolver,
            config=r_config,
        )

        results: list[RetrievalResult] = []
        t0 = time.perf_counter()
        for qid in tqdm(sorted(query_embeddings.keys(), key=str), desc=cfg_name, unit="q"):
            res = pipeline.retrieve(
                query_id=qid,
                query=query_embeddings[qid],
                dense_index=dense_index,
                lexical_index=lexical_index,
                manifest=manifest,
                top_k=100,
            )
            results.append(res)
        dur = time.perf_counter() - t0

        if cfg_name == "Hybrid with RRF":
            fused_results_for_config_4 = results

        run = RetrievalRun(
            run_id=f"scifact_{cfg_name.lower().replace(' ', '_')}",
            dataset_id=qrels_dataset.dataset_id,
            results=tuple(results),
        )
        report = evaluator.evaluate_run(run=run, qrels=qrels_dataset, projection_mode="document")
        reports[cfg_name] = report
        timings[cfg_name] = dur

        ndcg10 = report.metrics.get("ndcg@10", 0.0)
        rec100 = report.metrics.get("recall@100", 0.0)
        mrr10 = report.metrics.get("mrr@10", 0.0)
        print(
            f"  [Result] {cfg_name} in {dur:.2f}s | "
            f"nDCG@10: {ndcg10:.4f}, Recall@100: {rec100:.4f}, MRR@10: {mrr10:.4f}",
            flush=True,
        )

        if cfg_name == "BM25 only":
            print(f"\n>>> [Sanity Check: BM25 nDCG@10]: {ndcg10:.4f} <<<", flush=True)

    # Save fused results for Config 4 reuse
    fused_results_file = work_dir / "fused_results_config3.json"
    if fused_results_for_config_4:
        fused_results_file.write_text(
            json.dumps([r.model_dump(mode="json") for r in fused_results_for_config_4], indent=2),
            encoding="utf-8",
        )
        print(f"  [Saved] Fused candidates saved to {fused_results_file.name}", flush=True)

    # Format Configs 1-3 Summary Table & Payload
    summary_rows_1_3: list[dict[str, Any]] = []
    for c_name in [
        "BM25 only",
        "Dense only (MedCPT + FAISS)",
        "Hybrid with RRF",
    ]:
        rep = reports[c_name]
        m = rep.metrics
        dur_val = timings[c_name]
        row = {
            "configuration": c_name,
            "ndcg@10": round(m.get("ndcg@10", 0.0), 4),
            "recall@100": round(m.get("recall@100", 0.0), 4),
            "mrr@10": round(m.get("mrr@10", 0.0), 4),
            "total_latency_s": round(dur_val, 2),
            "latency_ms_per_query": round((dur_val / len(queries)) * 1000.0, 2),
        }
        summary_rows_1_3.append(row)

    mode_prefix = "smoke" if smoke_test else "full"
    partial_results_file = results_path / f"scifact_{mode_prefix}_configs1_3.json"
    partial_data = {
        "benchmark": "BEIR/SciFact",
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": mode_prefix,
        "stage": 1,
        "queries_evaluated": len(queries),
        "corpus_documents": len(corpus_dict),
        "corpus_chunks": chunk_count,
        "max_token_length": max_token_length,
        "hardware": {
            "device": "cpu",
            "processor": platform.processor(),
            "machine": platform.machine(),
            "threads": torch.get_num_threads(),
            "python": platform.python_version(),
        },
        "summary": summary_rows_1_3,
        "metrics": {k: v.metrics for k, v in reports.items()},
        "per_configuration_reports": {k: v.model_dump(mode="json") for k, v in reports.items()},
    }
    partial_results_file.write_text(json.dumps(partial_data, indent=2), encoding="utf-8")
    print(f"  [Saved] Configs 1-3 results saved to {partial_results_file}", flush=True)

    # If Stage 1 only: print table and exit before reranker
    if stage == "1":
        print("\n" + "=" * 92, flush=True)
        tbl_title = (
            f"SCIFACT ABLATION TABLE — STAGE 1 (CONFIGS 1-3, "
            f"{'SMOKE TEST' if smoke_test else f'FULL {len(queries)} QUERIES'})"
        )
        print(f"  {tbl_title}", flush=True)
        print("=" * 92, flush=True)
        header = (
            f"{'Configuration':<34} | {'nDCG@10':<9} | "
            f"{'Recall@100':<11} | {'MRR@10':<8} | {'Total Latency':<14} | {'Latency/Query':<15}"
        )
        print(header, flush=True)
        print("-" * 92, flush=True)
        for r_item in summary_rows_1_3:
            print(
                f"{r_item['configuration']:<34} | "
                f"{r_item['ndcg@10']:<9.4f} | "
                f"{r_item['recall@100']:<11.4f} | "
                f"{r_item['mrr@10']:<8.4f} | "
                f"{r_item['total_latency_s']:<13.2f}s | "
                f"{r_item['latency_ms_per_query']:<12.2f} ms/q",
                flush=True,
            )
        print("=" * 92, flush=True)
        print(
            f"\n  [Stage 1 Complete] Results saved to {partial_results_file}\n"
            f"  Stopping before Config 4 (Cross-Encoder) as requested.",
            flush=True,
        )
        return partial_data

    # 8. Probe Reranker & Run Config 4
    reranker = MedCPTReranker(
        config=RerankerConfig(
            model_id="ncbi/MedCPT-Cross-Encoder",
            device="cpu",
            batch_size=16,
            max_length=256,
        )
    )

    # Optional subset selection for Stage 2 (e.g. 100 queries)
    active_fused = fused_results_for_config_4
    active_qrels = qrels_dataset
    if subset_queries is not None and subset_queries < len(queries):
        rng = random.Random(42)
        sorted_all_qids = sorted(queries.keys(), key=str)
        sampled_qids = set(rng.sample(sorted_all_qids, subset_queries))
        active_fused = [r for r in fused_results_for_config_4 if r.query_id in sampled_qids]
        sub_qrels = {qid: qrels[qid] for qid in sampled_qids if qid in qrels}
        active_qrels = convert_beir_qrels_to_dataset(
            dataset_id=f"scifact_subset_{subset_queries}",
            qrels=sub_qrels,
            version="1.0.0",
        )
        print(
            f"  [Stage 2 Subset] Evaluating on {len(active_fused)} sampled queries (seed 42)",
            flush=True,
        )

    # Collect pairs to probe throughput
    sample_pairs: list[list[str]] = []
    for r in active_fused[:5]:
        cids = [c.chunk_id for c in r.candidates[:16]]
        recs = resolver.resolve(cids)
        for cid in cids:
            sample_pairs.append([r.query_text, recs[cid].text])

    measure_reranker_throughput(reranker, sample_pairs, batch_size=16)

    print("\n--- Running: Hybrid + RRF + Cross-Encoder (rerank top-30) ---", flush=True)
    ckpt_file = work_dir / "reranker_checkpoint.json"
    t0 = time.perf_counter()
    cfg4_results = run_configuration_4_with_checkpoints(
        fused_results=active_fused,
        reranker=reranker,
        resolver=resolver,
        checkpoint_file=ckpt_file,
        rerank_top_k=30,
        checkpoint_interval=25,
    )
    dur4 = time.perf_counter() - t0

    run4 = RetrievalRun(
        run_id="scifact_hybrid_rrf_cross_encoder",
        dataset_id=active_qrels.dataset_id,
        results=tuple(cfg4_results),
    )
    report4 = evaluator.evaluate_run(run=run4, qrels=active_qrels, projection_mode="document")
    cfg4_name = "Hybrid + RRF + Cross-Encoder"
    reports[cfg4_name] = report4
    timings[cfg4_name] = dur4

    ndcg10 = report4.metrics.get("ndcg@10", 0.0)
    rec100 = report4.metrics.get("recall@100", 0.0)
    mrr10 = report4.metrics.get("mrr@10", 0.0)
    print(
        f"  [Result] {cfg4_name} in {dur4:.2f}s | "
        f"nDCG@10: {ndcg10:.4f}, Recall@100: {rec100:.4f}, MRR@10: {mrr10:.4f}",
        flush=True,
    )

    # 9. Format Final Summary Table
    print("\n" + "=" * 92, flush=True)
    subset_tag = f" (SUBSET {len(active_fused)} QUERIES)" if subset_queries else ""
    mode_tag = "SMOKE TEST" if smoke_test else "FULL 300"
    tbl_title = f"FINAL SCIFACT ABLATION TABLE ({mode_tag}{subset_tag})"
    print(f"  {tbl_title}", flush=True)
    print("=" * 92, flush=True)
    header = (
        f"{'Configuration':<34} | {'nDCG@10':<9} | "
        f"{'Recall@100':<11} | {'MRR@10':<8} | {'Total Latency':<14} | {'Latency/Query':<15}"
    )
    print(header, flush=True)
    print("-" * 92, flush=True)

    summary_rows: list[dict[str, Any]] = []
    eval_queries_count = len(active_fused) if subset_queries else len(queries)
    for c_name in [
        "BM25 only",
        "Dense only (MedCPT + FAISS)",
        "Hybrid with RRF",
        "Hybrid + RRF + Cross-Encoder",
    ]:
        rep = reports[c_name]
        m = rep.metrics
        dur_val = timings[c_name]
        lat_per_q = (dur_val / eval_queries_count) * 1000.0
        row = {
            "configuration": c_name,
            "ndcg@10": round(m.get("ndcg@10", 0.0), 4),
            "recall@100": round(m.get("recall@100", 0.0), 4),
            "mrr@10": round(m.get("mrr@10", 0.0), 4),
            "total_latency_s": round(dur_val, 2),
            "latency_ms_per_query": round(lat_per_q, 2),
        }
        summary_rows.append(row)
        print(
            f"{c_name:<34} | "
            f"{row['ndcg@10']:<9.4f} | "
            f"{row['recall@100']:<11.4f} | "
            f"{row['mrr@10']:<8.4f} | "
            f"{dur_val:<13.2f}s | "
            f"{lat_per_q:<12.2f} ms/q",
            flush=True,
        )
    print("=" * 92, flush=True)

    # 10. Persist complete output JSON
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    sub_suffix = f"_subset{subset_queries}" if subset_queries else ""
    output_filename = f"scifact_{'smoke' if smoke_test else 'full'}{sub_suffix}_{timestamp}.json"
    output_file = results_path / output_filename

    final_payload = {
        "benchmark": "BEIR/SciFact",
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": "smoke" if smoke_test else "full",
        "queries_evaluated": eval_queries_count,
        "subset_queries": subset_queries,
        "corpus_documents": len(corpus_dict),
        "corpus_chunks": chunk_count,
        "max_token_length": max_token_length,
        "hardware": {
            "device": "cpu",
            "processor": platform.processor(),
            "machine": platform.machine(),
            "threads": torch.get_num_threads(),
            "python": platform.python_version(),
        },
        "summary": summary_rows,
        "per_configuration_reports": {k: v.model_dump(mode="json") for k, v in reports.items()},
    }
    output_file.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n  [Results File Saved] {output_file}", flush=True)

    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ClinSearch on BEIR SciFact.")
    parser.add_argument("--data-dir", default="data", help="Data directory (default: data).")
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Results directory (default: results).",
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="Run 'smoke' (20 queries, ~520 docs) or 'full' (300 queries, 5,183 docs).",
    )
    parser.add_argument(
        "--smoke-count",
        type=int,
        default=20,
        help="Number of queries for smoke test (default: 20).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum input token length for passages and queries (default: 256).",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "all"],
        default="all",
        help="Benchmark stage: '1' (Configs 1-3), '2' (Config 4 reranking), 'all' (1-4).",
    )
    parser.add_argument(
        "--subset-queries",
        type=int,
        default=None,
        help="Evaluate/rerank on a fixed random subset of N queries (e.g. 100, seed 42).",
    )
    args = parser.parse_args()

    run_benchmark(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        smoke_test=(args.mode == "smoke"),
        smoke_query_count=args.smoke_count,
        max_token_length=args.max_tokens,
        stage=args.stage,
        subset_queries=args.subset_queries,
    )


if __name__ == "__main__":
    main()
