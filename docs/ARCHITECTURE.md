# ClinSearch — Technical Architecture Reference

This document provides a comprehensive, component-by-component architectural specification of the **ClinSearch** biomedical information retrieval and Generative AI research-support platform.

---

## 1. System Overview

ClinSearch is an evidence-grounded information retrieval (IR) and Retrieval-Augmented Generation (RAG) platform tailored for biomedical literature exploration. The system indexes canonical biomedical documents (such as PubMed clinical trials), executes hybrid retrieval across dense vector space and lexical BM25 indices, fuses candidates via Reciprocal Rank Fusion (RRF), refines ranking using a domain-specific cross-encoder, and generates citation-attributed factual answers using a fine-tuned generative language model.

```mermaid
graph TD
    PubMedAPI["PubMed Entrez API"] --> Ingest["Ingestion Pipeline (M1)"]
    Ingest --> RawStore["Raw XML Store"]
    Ingest --> DocCorpus["DocumentCorpus Store"]
    DocCorpus --> Snapshot["Immutable Corpus Snapshot"]
    
    Snapshot --> Chunking["Deterministic Biomedical Chunking (M2.2)"]
    Chunking --> Chunks[("Document Chunks")]
    
    Chunks --> DenseEnc["MedCPT Article Encoder (M2.3)"]
    Chunks --> LexTok["Biomedical Tokenizer & BM25 (M2.4)"]
    
    DenseEnc --> FAISS["FAISS IndexFlatIP (Dense)"]
    LexTok --> BM25["Inverted Index (Lexical)"]
    
    FAISS --> HybridIndex["Persistent Hybrid Index (M5.1)"]
    BM25 --> HybridIndex
    
    UserQuery["User Query / Question"] --> Facade["ClinSearchAppService Facade (M5.2)"]
    CLI["CLI (M5.2 / M5.4)"] --> Facade
    REST["FastAPI REST API (M5.3)"] --> Facade
    WebUI["Interactive Dashboard (M5.3)"] --> REST
    
    Facade --> RetPipe["Retrieval Pipeline (M3)"]
    RetPipe --> MedCPTQuery["MedCPT Query Encoder"]
    MedCPTQuery --> FAISS
    RetPipe --> BM25
    FAISS --> TopDense["Dense Candidates"]
    BM25 --> TopLex["Lexical Candidates"]
    TopDense --> RRF["Reciprocal Rank Fusion"]
    TopLex --> RRF
    RRF --> CrossEnc["MedCPT Cross-Encoder Reranker"]
    CrossEnc --> Reranked["Reranked Candidates"]
    
    Reranked --> Evidence["Evidence Selection & Budgeting (M4)"]
    Evidence --> Resolver["Persistent Chunk Resolver"]
    Resolver --> Prompt["Token-Budgeted Prompt Builder"]
    Prompt --> GenModel["Qwen2.5-1.5B-Instruct / Mock"]
    GenModel --> Parser["Strict JSON & Claim Parser"]
    Parser --> Validator["Citation Validation & Abstention"]
    Validator --> FinalResponse["Grounded Response Envelope"]
```

---

## 2. Design Goals

1. **First-Principles AI Engineering**: Built without opaque frameworks (such as LangChain or LlamaIndex). Every stage—from tokenization to rank fusion and citation validation—is transparent, inspectable, and independently testable.
2. **Strict Separation of Concerns**: Strict decoupling across data ingestion, corpus persistence, chunking, indexing, retrieval, reranking, generation, evaluation, API, and UI.
3. **Snapshot-Bound Determinism**: Indexes are strictly bound to immutable corpus snapshots via cryptographic digests (`snapshot_digest`), preventing index drift.
4. **Biomedical Safety & Grounding**: The system operates strictly as a literature research-support tool. It enforces deterministic abstention when evidence is insufficient or unsupported, validates claim citations against retrieved passages, and never provides autonomous medical diagnoses or treatment recommendations.
5. **Zero-Network Bootstrap**: Includes bundled authentic clinical trial data and precomputed indices, enabling offline setup and verification with zero external API calls or model downloads.

---

## 3. Domain Model Layer

- **Source Module**: [`clinsearch.data.models`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/models)
- **Base Model**: `BaseDomainModel` (inherits from `pydantic.BaseModel` with `frozen=True`, `extra="forbid"`, `str_strip_whitespace=True`).
- **Core Entities**:
  - `BiomedicalDocument`: Canonical envelope holding document identifiers, title, abstract sections, full text sections, authors, journal metadata, publication date, MeSH terms, and provenance.
  - `DocumentIdentifiers`: Immutable identifier tuple comprising primary `document_id` (e.g. `pmid:35172054`), optional `pmid`, optional `doi`, and secondary identifiers.
  - `ProvenanceRecord`: Audit envelope recording source name, ingestion timestamp, raw payload hash, parser version, and transform lineage.
- **Invariants**: All domain models are immutable (frozen). Unvalidated or mutating state is forbidden.

---

## 4. PubMed Ingestion Pipeline

- **Source Module**: [`clinsearch.data.pubmed`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/pubmed)
- **Components**:
  - `PubMedClient`: E-Utilities client interfacing with NCBI `ESearch` and `EFetch`. Implements exponential backoff, rate limiting (3 requests/sec without API key, 10 requests/sec with key), and chunked retrieval.
  - `PubMedArticleParser`: Deterministic XML parser converting standard `<PubmedArticleSet>` payloads into canonical `BiomedicalDocument` instances.
  - `RawXmlStore`: Local filesystem repository preserving verbatim raw XML payloads partitioned by batch UUID and timestamp for provenance audits.
- **Failure Behavior**: Network timeouts trigger bounded exponential backoff retries. Malformed XML elements are captured in validation error collections without aborting valid sibling articles in the same batch.

---

## 5. Canonical Corpus Layer

- **Source Module**: [`clinsearch.data.corpus.repository.DocumentCorpus`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/corpus/repository.py)
- **Storage Layout**:
  - Filesystem-based JSON document store using atomic single-file envelopes.
  - Deterministic 2-tier path sharding: `<corpus_dir>/<shard>/<stem>__<suffix>.json`.
  - Secondary in-memory indexing for O(1) lookup by `document_id`, `pmid`, and `doi`.
- **Invariants**:
  - Primary document IDs and DOIs are strictly unique across the corpus. Collisions raise `DuplicateDocumentError` or `DoiConflictError`.
  - Documents are append-only. Mutation requires explicit replacement with version increments.

---

## 6. Snapshot Model & Integrity

- **Source Module**: [`clinsearch.data.corpus.models.CorpusManifest`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/corpus/models.py)
- **Snapshot Identity**:
  - A snapshot freezes a specific state of the corpus identified by a `snapshot_id` (e.g. `demo_snap_v1`).
  - `snapshot_digest`: 64-character SHA-256 hash computed over the sorted, canonical JSON representations of all document envelopes included in the snapshot.
- **Verification API**:
  - `corpus.verify_snapshot(manifest)`: Performs byte-level audit verifying that every referenced document file exists on disk, its content hash matches the manifest entry, and the aggregate digest is intact.
- **Invariants**: Downstream indexes cannot be built or loaded without binding to an authoritatively verified `snapshot_id` and `snapshot_digest`.

---

## 7. Deterministic Biomedical Chunking

- **Source Module**: [`clinsearch.data.chunking`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/chunking)
- **Strategy**:
  - Structure-aware splitting: Respects abstract sections (`BACKGROUND`, `METHODS`, `RESULTS`, `CONCLUSIONS`) and clinical section headers.
  - Sentence-boundary aware tokenizer token budgeting.
  - Chunk ID schema: `chk_<doc_id_hash>_<chunk_index:04d>` (e.g. `chk_35172054_0001`).
- **Configuration**:
  - Target chunk size: 256 tokens.
  - Overlap: 32 tokens.
  - Semantic fingerprint: 16-character SHA-256 digest (`e9f8852a04f95bae` for default settings).
- **Invariants**: Identical document text and chunking configuration produce identical chunk IDs and token sequences across platforms.

---

## 8. Embedding Layer

- **Source Module**: [`clinsearch.data.embeddings`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/embeddings)
- **Asymmetric Dual-Encoder Architecture**:
  - **Document / Passage Encoder**: `ncbi/MedCPT-Article-Encoder` (pinned revision: `d05a736da4bb84ee4057b7f7999485be6ed85465`).
  - **Query Encoder**: `ncbi/MedCPT-Query-Encoder` (pinned revision: `d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc`).
- **Vector Specification**:
  - Dimension: 768.
  - Normalization: L2 unit norm ($||\mathbf{v}||_2 = 1.0$), transforming inner product into cosine similarity.
  - Pooling: `[CLS]` token representation.
  - Execution precision: Float32.
- **Semantic Fingerprint**:
  - 16-character SHA-256 digest computed over model IDs, revisions, pooling strategy, input token limits, and normalization settings.
  - Authoritative default fingerprint: `c4491c53f2704c95`.
  - Excludes execution parameters (batch size, device) to guarantee vector-space invariance.

---

## 9. Vector & Lexical Indexing

- **Source Module**: [`clinsearch.data.indexing`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/indexing)
- **Dense Vector Index**:
  - Native FAISS `IndexFlatIP` (exact maximum inner product search).
  - Exact search guarantees 100% vector recall (no approximation artifacts).
- **Lexical Index**:
  - Okapi BM25 inverted index with parameter tuning ($k_1 = 1.5, b = 0.75$).
  - Tokenizer: Deterministic biomedical tokenizer preserving clinical terminology, chemical formulas, and punctuation-sensitive gene/protein names.
- **Row-to-Chunk Mapping**:
  - `chunk_ids.json`: Parallel sequence mapping FAISS row indices $[0, N-1]$ to opaque chunk IDs.
  - Strict 1:1 row alignment verified on index load.

---

## 10. Index Persistence & Provenance

- **Source Module**: [`clinsearch.data.indexing.persistence.IndexRepository`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/data/indexing/persistence.py)
- **Directory Structure**:
  ```
  <index_dir>/<index_id>/
  ├── manifest.json       # Index metadata, provenance, fingerprints & file SHA-256 checksums
  ├── dense.faiss         # Serialized FAISS IndexFlatIP binary
  ├── chunk_ids.json      # Ordered JSON list of chunk IDs
  ├── lexical.json        # Serialized BM25 inverted index
  └── chunks.jsonl        # Serialized DocumentChunk records
  ```
- **Integrity Validation on Load**:
  1. Manifest JSON schema validation.
  2. SHA-256 checksum verification for every constituent file.
  3. FAISS vector dimension and vector count verification against manifest.
  4. Exact alignment check: `dense.ntotal == len(chunk_ids) == len(lexical.chunk_ids) == count(chunks.jsonl)`.
  5. Embedding fingerprint compatibility check against active embedding configuration.
  6. Failure to verify any invariant raises `IncompatibleIndexError` or `CorruptIndexError`.

---

## 11. Multi-Stage Retrieval Pipeline

- **Source Module**: [`clinsearch.retrieval.pipeline.RetrievalPipeline`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/retrieval/pipeline.py)
- **Workflow**:
  1. Query is embedded via `MedCPT-Query-Encoder` (dense branch).
  2. Query is tokenized via biomedical tokenizer (lexical branch).
  3. Parallel retrieval: FAISS retrieves top-$k_{dense}$ candidates; BM25 retrieves top-$k_{lexical}$ candidates.
  4. Candidate union: Merges candidates from both branches.
  5. Fusion: Applies Reciprocal Rank Fusion (RRF).
  6. Reranking: Top fusion candidates are scored by the cross-encoder.
  7. Output: Ranked `RetrievalResult` envelope with stage latencies and provenance.

---

## 12. Reciprocal Rank Fusion (RRF)

- **Source Module**: [`clinsearch.retrieval.fusion`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/retrieval/fusion.py)
- **Algorithm**:
  $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{dense}, \text{lexical}\}} \frac{I(d \in R_m)}{k_{rrf} + \text{rank}_m(d)}$$
  where $k_{rrf} = 60$ (standard smoothing constant), and $\text{rank}_m(d) \ge 1$.
- **Tie-Breaking**: Deterministic secondary ordering using `(-rrf_score, chunk_id)`.

---

## 13. Cross-Encoder Reranking

- **Source Module**: [`clinsearch.reranking.medcpt_reranker.MedCPTReranker`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/reranking/medcpt_reranker.py)
- **Model**: `ncbi/MedCPT-Cross-Encoder` (pinned revision: `71caf65d4927987813984f54c284405a13fcca49`).
- **Scoring**:
  - Evaluates sequence pairs `(query_text, chunk_text)` with maximum sequence length of 512 tokens.
  - Raw scalar classification logits are used directly as relevance scores.
  - Higher logit indicates greater biomedical relevance.
- **Deterministic Ordering**: Sort key: `(-rerank_score, chunk_id)`.

---

## 14. Evidence Selection & Persistent Resolver

- **Source Modules**:
  - Resolver: [`clinsearch.retrieval.persistent_resolver.PersistentChunkResolver`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/retrieval/persistent_resolver.py)
  - Evidence Packer: [`clinsearch.generation.evidence`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/generation/evidence.py)
- **Persistent Resolver**: Reads directly from `<index_dir>/<index_id>/chunks.jsonl` using indexed byte offsets, allowing instant retrieval of full chunk text without keeping all chunks in memory or reading the raw corpus.
- **Packaging Rules**:
  - Maximum evidence items: 5 chunks (configurable).
  - Maximum chunks per parent document: 2 chunks (ensures diversity across clinical trials).
  - Token budget enforcement: Drops lower-ranked chunks that would exceed `max_evidence_tokens` (default: 2048).
  - Plain evidence numbering: Assigns local identifiers `E1`, `E2`, ..., `En` based on reranked relevance order.

---

## 15. RAG Generation Pipeline

- **Source Module**: [`clinsearch.generation.pipeline.RagPipeline`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/generation/pipeline.py)
- **Generative Models**:
  - **Real Mode**: `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`).
  - **Mock Mode**: Deterministic offline mock provider generating citation-attributed answers from retrieved text without neural inference.
- **Inference Parameters**:
  - Temperature: 0.0 (greedy decoding for deterministic reproducibility).
  - Max new tokens: 512.
  - Repetition penalty: 1.05.

---

## 16. Prompt & Token Budgeting

- **Source Module**: [`clinsearch.generation.prompt`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/generation/prompt.py)
- **Structure**:
  - System Prompt: Strict biomedical research-support instruction. Directs model to output valid JSON with explicit claim-level citations and to abstain when evidence is absent or contradictory.
  - Context Payload: Formatted evidence blocks labeled `[E1]`, `[E2]`, etc., with document PMID and section metadata.
  - User Question: Clinical research inquiry.
- **Safety Margin**: 128 buffer tokens reserved below the model context window to prevent truncation of JSON closing tags.

---

## 17. Answer Schema & Strict Parsing

- **Source Module**: [`clinsearch.generation.parser`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/generation/parser.py)
- **Expected Model Output Schema**:
  ```json
  {
    "answer_text": "Paxlovid significantly reduced COVID-19-related hospitalization...",
    "claims": [
      {
        "claim_id": "C1",
        "text": "Nirmatrelvir plus ritonavir reduced risk of hospitalization or death by 89% in high-risk patients.",
        "citations": ["E1"]
      }
    ],
    "citations_used": ["E1"],
    "insufficient_evidence": false
  }
  ```
- **Parsing Invariants**:
  - Extracts markdown code blocks (```json ... ```) or bare JSON objects.
  - Validates through Pydantic `GeneratedAnswer` schema.
  - Fallback: If JSON parsing fails, extracts plain text and flags invalid citations.

---

## 18. Citation Validation

- **Source Module**: [`clinsearch.generation.citation`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/generation/citation.py)
- **Validation Engine**:
  - Checks every citation in `claim.citations` against the set of supplied evidence IDs (`{"E1", "E2", ...}`).
  - Rejects hallucinated citations (e.g. `E9` when only `E1` and `E2` were supplied).
  - Verifies that every claim has at least one valid citation (claims without citations are flagged in `uncited_claims`).
  - Output: `CitationValidationResult` recorded in `ValidationProvenance`.

---

## 19. Abstention Behavior

ClinSearch supports two explicit abstention pathways:

1. **Deterministic Pre-Generation Abstention**:
   - If the top reranker logit is below `min_reranker_score` (if configured) or if zero relevant candidates pass retrieval filters.
   - The pipeline returns an abstention response immediately, performing **zero** generative model calls.
   - Marked with `abstention_type="deterministic_pre_generation"`.
2. **Model-Declared Evidence Abstention**:
   - When retrieved evidence does not contain sufficient factual support for the clinical question, the prompt instructs the model to set `"insufficient_evidence": true`.
   - The system validates that claims are empty and formats a standardized abstention notice.
   - Marked with `abstention_type="model_declared"`.

---

## 20. Application Service Facade

- **Source Module**: [`clinsearch.service.app_service.ClinSearchAppService`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/service/app_service.py)
- **Responsibilities**:
  - Unifies indexing, retrieval, reranking, and generation under a single cohesive interface.
  - Validates index integrity on instantiation.
  - Manages thread-safe lazy model initialization (`_query_encoder_lock`, `_cross_encoder_lock`, `_generator_lock`).
  - Exposes `search()`, `ask()`, and `get_stats()`.
  - Resolves hardware execution device (`auto` $\rightarrow$ `cuda` if available, else `cpu`).

---

## 21. Command-Line Interface (CLI)

- **Source Module**: [`clinsearch.cli`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/cli.py)
- **Subcommands**:
  - `version`: Display semantic version.
  - `info`: Display application metadata and Python runtime environment.
  - `config-check`: Validate environment variables and display active Settings.
  - `ingest`: Ingest PubMed literature XML by query or PMIDs into raw archive.
  - `corpus ingest`: Ingest PubMed literature directly into `DocumentCorpus`.
  - `index build`: Build snapshot-bound persistent hybrid search index.
  - `search`: Execute multi-stage hybrid search with cross-encoder reranking.
  - `ask`: Evidence-grounded biomedical RAG question answering.
  - `eval`: Run retrieval or RAG evaluation against benchmark datasets.
  - `serve`: Launch FastAPI server and interactive literature dashboard.
  - `demo-seed`: Bootstrap demo corpus and precomputed index offline.

---

## 22. REST API Architecture

- **Source Module**: [`clinsearch.api`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/api)
- **Endpoints**:
  - `GET /health`: Health status, application version, active index ID, and resolved device. Zero model weights loaded.
  - `GET /api/v1/stats`: Authoritative `ApplicationStats` (chunk counts, index metadata, model initialization state).
  - `POST /api/v1/search`: Accepts `SearchApiRequest(query, top_k)`, returns `RetrievalResult`.
  - `POST /api/v1/ask`: Accepts `AskApiRequest(question, top_k, mode)`, returns `RagResponse`.
- **CORS & Middleware**: Configured for local development and container deployments. Structured error responses return `ErrorResponse(detail, error_type)`.

---

## 23. Interactive Literature Dashboard (Web UI)

- **Source Module**: [`clinsearch.ui`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/ui)
- **Static Assets**:
  - `index.html`: Semantic HTML5 single-page application.
  - `style.css`: Modern biomedical aesthetic with curated slate/teal color palette, responsive CSS grid, card styling, and accessibility indicators.
  - `app.js`: Vanilla ES6 JavaScript application controller. Implements reactive tabs (Hybrid Search vs Ask RAG), citation drawer inspection, and dynamic latency/stats updates.
- **Zero Framework Overhead**: No React/Vue/Node build step required. Served directly as static files by FastAPI.

---

## 24. Deterministic Demo Seed

- **Source Module**: [`clinsearch.demo.seed`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/demo/seed.py)
- **Lifecycle**:
  - **Cold State**: Parses bundled 25-record COVID-19 antiviral XML (`demo_pubmed_corpus.xml`), ingests into `DocumentCorpus` with pinned timestamp (`2024-01-01T00:00:00Z`), verifies snapshot `demo_snap_v1`, copies precomputed index files, and verifies via `IndexRepository.load_with_resolver("demo_v1")`.
  - **Warm State (Idempotent)**: Checks existing snapshot and index integrity. If intact, performs zero writes and returns `already_seeded`.
  - **Corrupted State**: Detects missing or altered artifacts without `--force` and raises `DemoSeedError` (exit code 1).
  - **Forced Recovery**: With `--force`, removes corrupted demo artifacts and cleanly reinstalls from immutable package resources.
- **Zero Network Guarantee**: Does not make HTTP requests and does not invoke transformer model loaders.

---

## 25. Multi-Stage Containerization

- **Files**: [`Dockerfile`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/Dockerfile), [`docker/entrypoint.sh`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/docker/entrypoint.sh), [`.dockerignore`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/.dockerignore)
- **Builder Stage**: Uses `python:3.13-slim-bookworm` with `uv` to build virtual environment `/app/.venv`.
- **Runner Stage**:
  - Base: `python:3.13-slim-bookworm`.
  - Non-root user: `appuser` (UID 10001, GID 10001).
  - Volumes: `["/app/data", "/app/.cache/huggingface"]`.
  - Exposed Port: 8000.
  - Healthcheck: Standard library `urllib.request` probing `http://localhost:8000/health`. Zero `curl` dependency.
  - Entrypoint: Checks if `demo_v1` exists and is intact; auto-seeds if missing; execs `clinsearch serve --host 0.0.0.0 --port 8000`.

---

## 26. Evaluation Separation

- **Source Module**: [`clinsearch.evaluation`](file:///C:/Users/KIIT0001/Desktop/Projects/Philips/ClinSearch/src/clinsearch/evaluation)
- **Separation Principle**:
  - **Retrieval Evaluation**: Evaluates retrieval accuracy (Recall@k, Precision@k, MRR@k, nDCG@k, MAP@k) using standard TREC-style qrels without invoking generative models.
  - **Generation Evaluation**: Evaluates claim attribution, citation coverage, citation validity, claim support precision, and abstention accuracy.
  - Cross-layer interference is eliminated: retrieval quality issues cannot masquerade as generation failures, and vice versa.

---

## 27. Failure Modes & Error Handling

| Scenario | System Response | Error / Behavior |
| :--- | :--- | :--- |
| **Corrupted Index Artifact** | `IndexRepository.load_with_resolver` fails checksum or count check | Raises `CorruptIndexError`; server aborts startup |
| **Fingerprint Mismatch** | Manifest embedding fingerprint $\ne$ active config | Raises `IncompatibleIndexError` |
| **NCBI Rate Limit / Outage** | Exponential backoff with jitter up to max retries | Raises `PubMedApiError` if retries exhausted |
| **Insufficient Evidence** | Pre-generation threshold or model declaration | Deterministic or model-declared abstention response |
| **Hallucinated Citation** | Citation validator detects non-existent evidence ID | Marked as invalid; recorded in `ValidationProvenance` |
| **Unanswerable Clinical Advice** | Prompt policy and safety boundary | Abstains with clinical advice refusal notice |

---

## 28. Security & Secret Handling

- **No Hardcoded Secrets**: NCBI API keys and environment overrides are managed exclusively through environment variables (`CLINSEARCH_` prefix) or `.env` files.
- **Git Exclusions**: `.gitignore` and `.dockerignore` prevent accidental commits or container copies of `.env`, certificates, test caches, and log files.
- **Unprivileged Execution**: Docker container runs strictly as non-root `appuser` (UID 10001).
- **Input Sanitization**: Query inputs to the REST API are bounded (`min_length=1`, `max_length=1000`) and validated via Pydantic.

---

## 29. Reproducibility

- **Pinned Model Weights**: Every neural model is pinned to an immutable Hugging Face commit SHA.
- **Deterministic Sampling**: Generation uses `temperature=0.0` (greedy decoding).
- **Hash-Pinned Provenance**: Queries, prompts, chunk configurations, and corpus snapshots carry cryptographic fingerprints.
- **Fixed Timestamps for Fixtures**: Bundled demo seed data uses a fixed timestamp (`2024-01-01T00:00:00Z`) to ensure byte-exact SHA-256 snapshot digests across environments.

---

## 30. Testing Strategy

ClinSearch enforces automated test coverage exceeding 90% across the codebase:

```bash
# Unit & Integration Test Suite with Coverage
uv run pytest --cov=clinsearch --cov-report=term-missing --cov-fail-under=90

# Static Type Verification
uv run mypy src tests

# Code Formatting & Style Checks
uv run ruff format --check .
uv run ruff check .
```

The test suite contains **655 unit and integration tests** verifying data ingestion, parsing, chunking, indexing, retrieval fusion, cross-encoder reranking, evidence packing, citation validation, CLI subcommands, REST endpoints, and container static security rules.
