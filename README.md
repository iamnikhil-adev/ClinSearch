# ClinSearch — Evidence-Grounded Biomedical Literature Search & RAG

[![Python](https://img.shields.io/badge/Python-3.13%20%7C%203.14-blue.svg?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/Vector%20Index-FAISS--CPU-00599C.svg)](https://github.com/facebookresearch/faiss)
[![HuggingFace](https://img.shields.io/badge/LLM-Qwen2.5--1.5B--Instruct-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%200.115%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/type%20checking-mypy%20strict-blue.svg)](https://mypy.readthedocs.io/)
[![Coverage](https://img.shields.io/badge/tests%20coverage-92.15%25-brightgreen.svg)](tests/)

ClinSearch is an evidence-grounded biomedical information retrieval and Retrieval-Augmented Generation (RAG) platform designed to support scientific researchers and clinicians in exploring peer-reviewed biomedical literature. Engineered from first principles rather than wrapped in generic AI frameworks, ClinSearch integrates automated PubMed XML ingestion, canonical document persistence, structure-aware chunking, hybrid retrieval (dense MedCPT embeddings + lexical BM25), Reciprocal Rank Fusion (RRF), cross-encoder neural reranking, and citation-grounded answer synthesis. The system enforces strict claim-level passage attribution and deterministic evidence abstention, operating under a strict research-support boundary with no autonomous diagnostic or clinical decision-making capabilities.

> [!IMPORTANT]
> **Biomedical Safety & Research Disclaimer**
>
> **ClinSearch is a biomedical literature research-support system. It is not a diagnostic, treatment, or autonomous clinical decision-making engine.**
>
> - **Evidence Attribution**: All generated statements are synthesized from retrieved source literature chunks and subjected to deterministic passage-citation verification.
> - **Deterministic Abstention**: When evidence is missing, contradictory, or insufficient, the system is designed to abstain rather than synthesize unsubstantiated medical claims.
> - **Professional Oversight**: Outputs represent synthetic summaries of published literature and must be independently verified by qualified healthcare professionals before informing any clinical inquiry or practice.

---

## Dashboard Preview

<p align="center">
  <img src="docs/images/dashboard.png" alt="ClinSearch dashboard" width="100%" />
</p>

---

## Architecture

ClinSearch enforces strict separation between data ingestion, corpus persistence, indexing, multi-stage retrieval, cross-encoder reranking, evidence budgeting, generative synthesis, and evaluation.

```mermaid
flowchart TD
    subgraph Data Layer
        PM[PubMed Entrez API] --> Ingest[PubMed Ingest Pipeline]
        Ingest --> Corpus[(DocumentCorpus)]
        Corpus --> Snap[Immutable Corpus Snapshot]
        Snap --> Chunk[Deterministic Biomedical Chunking]
    end

    subgraph Indexing Layer
        Chunk --> DenseEnc[MedCPT Article Encoder]
        Chunk --> LexTok[Biomedical Tokenizer & BM25]
        DenseEnc --> FAISS[(FAISS IndexFlatIP)]
        LexTok --> BM25[(Inverted Index)]
        FAISS --> IndexRepo[(Persistent Hybrid Index Repo)]
        BM25 --> IndexRepo
    end

    subgraph Service & Facade Layer
        CLI[ClinSearch CLI] --> Facade[ClinSearchAppService Facade]
        REST[FastAPI REST API] --> Facade
        UI[Interactive Literature Dashboard] --> REST
    end

    subgraph Retrieval Pipeline
        Facade --> QueryEnc[MedCPT Query Encoder]
        QueryEnc --> DenseSearch[FAISS Dense Search]
        Facade --> LexSearch[BM25 Lexical Search]
        DenseSearch --> Fusion[Reciprocal Rank Fusion]
        LexSearch --> Fusion
        Fusion --> CrossEnc[MedCPT Cross-Encoder Reranker]
        CrossEnc --> Candidates[Reranked Evidence Candidates]
    end

    subgraph Generation & Grounding
        Candidates --> Resolver[Persistent Chunk Resolver]
        Resolver --> Packer[Evidence Packer & Token Budgeter]
        Packer --> GenPrompt[Structured JSON Prompt]
        GenPrompt --> LLM[Qwen2.5-1.5B / Mock Provider]
        LLM --> Parser[Strict JSON & Claim Parser]
        Parser --> Validator[Citation Validator & Abstention Gate]
        Validator --> Envelope[Grounded RagResponse Envelope]
    end
```

---

## Why the Architecture is Deliberately Explicit

Many modern AI prototypes rely on heavy orchestration frameworks (such as LangChain or LlamaIndex). ClinSearch intentionally rejects this approach in favor of explicit, modular Python AI engineering:

1. **Decoupled Failure Surfaces**: Retrieval failures (finding the wrong documents) and generative failures (misinterpreting evidence or hallucinating) are isolated and measured independently.
2. **Transparent Provenance**: Every output carries immutable cryptographic fingerprints tracing the exact corpus snapshot, query embedding configuration, cross-encoder revision, and generative prompt template.
3. **Inspectable Ranking Algorithms**: Reciprocal Rank Fusion ($k=60$) and cross-encoder logit ranking are implemented in clean, testable pure functions without hidden framework side effects.
4. **Safety Verification at System Boundaries**: In high-stakes biomedical informatics, claim citation validation and abstention gates must be first-class architectural components, not buried in prompt strings.
5. **Deterministic Offline Testability**: Zero-network fixtures allow developers and CI pipelines to test the entire retrieval and RAG lifecycle without external network dependencies.

---

## 3-Minute Quickstart

ClinSearch includes a pre-packaged demo seed consisting of 25 real peer-reviewed clinical trial articles on COVID-19 antiviral therapeutics along with precomputed MedCPT hybrid index artifacts.

### 1. Installation

Clone the repository and install dependencies using `uv`:

```bash
git clone https://github.com/user/ClinSearch.git
cd ClinSearch
uv sync --extra dev
```

### 2. Deterministic Demo Seed (Zero Network Calls)

Bootstrap the local canonical corpus and precomputed hybrid search index:

```bash
uv run clinsearch demo-seed
```

_This step extracts bundled package data, creates verified snapshot `demo_snap_v1`, copies precomputed index `demo_v1`, and verifies SHA-256 checksums with **zero** HTTP requests and **zero** neural weight downloads._

### 3. Launch Web Dashboard & REST API

```bash
uv run clinsearch serve --host 127.0.0.1 --port 8000
```

Open [**http://127.0.0.1:8000**](http://127.0.0.1:8000) in your browser.

> [!NOTE]
> The demo seed is completely offline. For answer generation (`clinsearch ask`), you can select `--mode mock` for instant offline extractive answers built from the retrieved evidence (no LLM), or `--mode real` to run neural inference with `Qwen2.5-1.5B-Instruct`.

### Docker & Hosting

```bash
docker build -t clinsearch . && docker run --rm -p 8000:8000 clinsearch
```

See [docs/DEPLOY.md](docs/DEPLOY.md) for automatic deploys to a free Hugging Face Space.

---

## Command-Line Interface (CLI)

ClinSearch provides a comprehensive CLI for operators and researchers:

```bash
# Execute multi-stage hybrid search with cross-encoder reranking
uv run clinsearch search "Paxlovid efficacy in high-risk outpatients" --top-k 5

# Evidence-grounded QA via offline deterministic mock mode
uv run clinsearch ask "What is the efficacy of Paxlovid?" --mode mock

# Evidence-grounded QA via real local transformer inference
uv run clinsearch ask "What was the primary endpoint of the EPIC-HR trial?" --mode real

# Output structured JSON response envelope
uv run clinsearch ask "What is Paxlovid?" --mode mock --json

# Run automated RAG benchmark evaluation
uv run clinsearch eval --mode rag

# Check application environment and runtime device
uv run clinsearch info
```

---

## REST API Overview

ClinSearch exposes high-performance FastAPI endpoints for headless integration:

### 1. Health Status

`GET /health`

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "index_id": "demo_v1",
  "device": "cpu"
}
```

### 2. Multi-Stage Hybrid Search

`POST /api/v1/search`

```bash
curl -X POST http://127.0.0.1:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "paxlovid hospitalization reduction", "top_k": 2}'
```

### 3. Evidence-Grounded Question Answering

`POST /api/v1/ask`

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was the observed efficacy of nirmatrelvir/ritonavir in the EPIC-HR trial?",
    "top_k": 3,
    "mode": "mock"
  }'
```

**Example Structured Response**:

```json
{
  "query_id": "query_7e2a91b4",
  "question": "What was the observed efficacy of nirmatrelvir/ritonavir in the EPIC-HR trial?",
  "answer": "Nirmatrelvir plus ritonavir reduced COVID-19-related hospitalization or death by 89% in high-risk outpatients. [E1]",
  "claims": [
    {
      "claim_id": "C1",
      "text": "Nirmatrelvir plus ritonavir reduced COVID-19-related hospitalization or death by 89% in high-risk outpatients.",
      "citations": ["E1"]
    }
  ],
  "citations": ["E1"],
  "evidence": [
    {
      "evidence_id": "E1",
      "chunk_id": "chk_35172054_0001",
      "document_id": "35172054",
      "text": "Among high-risk outpatients with Covid-19, treatment with nirmatrelvir plus ritonavir resulted in an 89% lower risk of hospitalization or death than placebo...",
      "retrieval_rank": 1,
      "retrieval_score": 5.421,
      "source_stage": "reranked"
    }
  ],
  "insufficient_evidence": false,
  "abstention_type": "none"
}
```

---

## Engineering Highlights

- **Canonical Pydantic Envelopes**: Strict type annotations and runtime data validation using Pydantic models.
- **Deterministic Snapshot Binding**: Indexes are cryptographically tied to immutable corpus snapshots via a 64-character SHA-256 digest (`snapshot_digest`), preventing index drift.
- **Asymmetric Biomedical Embeddings**: Employs `ncbi/MedCPT-Article-Encoder` for passages and `ncbi/MedCPT-Query-Encoder` for queries with normalized cosine-compatible vector geometries.
- **Exact Vector Search**: Native FAISS `IndexFlatIP` provides exact nearest-neighbor search, eliminating approximate-search recall degradation.
- **Reciprocal Rank Fusion (RRF)**: Combines dense semantic generalization with lexical BM25 exact term matching ($k_{rrf}=60$).
- **Cross-Encoder Neural Reranking**: Domain-specific sentence-pair scoring using `ncbi/MedCPT-Cross-Encoder`.
- **Persistent Chunk Resolver**: Direct zero-copy disk access to passage text via indexed `chunks.jsonl` offsets.
- **Atomic Index Persistence**: Strict directory manifests with SHA-256 verification of all index files before initialization.
- **Thread-Safe Lazy Lifecycle**: Instant application startup with zero neural weights loaded until first inference, protected by concurrency locks.
- **Claim-Level Citation Validation**: Deterministic post-generation verification ensuring every claim resolves to an exact retrieved passage ID.
- **Multi-Stage Abstention**: Supports both deterministic pre-generation threshold abstention and model-declared evidence insufficiency.

---

## Technology Stack & Architectural Invariants

| Layer                  | Technology                 | Purpose                         | Architectural Invariant                                         |
| :--------------------- | :------------------------- | :------------------------------ | :-------------------------------------------------------------- |
| **Domain Models**      | Pydantic v2                | Typed validation boundaries     | All core models are frozen (immutable); extra fields forbidden. |
| **Corpus Persistence** | JSON Filesystem Store      | Canonical document storage      | Primary document IDs and DOIs are strictly unique.              |
| **Snapshots**          | SHA-256 Digest             | Immutable dataset versioning    | Index builds require authoritatively verified snapshot digests. |
| **Dense Embeddings**   | MedCPT Article & Query     | Domain neural representations   | Pinned revision; unit L2-normalized 768-d float32 vectors.      |
| **Dense Indexing**     | FAISS `IndexFlatIP`        | Exact vector retrieval          | Exact inner product search; 1:1 row alignment to chunk IDs.     |
| **Lexical Indexing**   | Okapi BM25                 | Keyword & entity matching       | Tokenizer preserves clinical abbreviations and gene symbols.    |
| **Fusion**             | Reciprocal Rank Fusion     | Hybrid score aggregation        | Order-preserving tie-breaking: `(-score, chunk_id)`.            |
| **Reranking**          | MedCPT Cross-Encoder       | Pairwise relevance scoring      | Raw classification logits used directly as ranking signal.      |
| **Generation**         | Qwen2.5-1.5B-Instruct      | Evidence synthesis & QA         | Greedy decoding (`temperature=0.0`) for deterministic output.   |
| **API Framework**      | FastAPI & Uvicorn          | REST routing & documentation    | Zero neural model weights loaded during `/health` probes.       |
| **Frontend**           | Vanilla HTML5 / CSS3 / ES6 | Interactive research UI         | Served as static assets; zero external npm/build dependencies.  |
| **Packaging**          | `uv` & Hatchling           | Dependency & package management | Bundled demo XML and index artifacts verified in built wheels.  |

---

## Limitations & System Boundaries

- **Demo Corpus Scope**: The bundled demo dataset contains 25 peer-reviewed trials (114 chunks) focused on COVID-19 antiviral therapies. Queries outside this domain will return low relevance scores and trigger abstention.
- **Hardware Profile for Real Generation**: In `real` generation mode, running `Qwen2.5-1.5B-Instruct` on CPU requires sufficient system memory and may take several seconds per query. CUDA GPU acceleration is automatically utilized when available.
- **Non-Diagnostic Scope**: ClinSearch does not provide clinical diagnoses, individualized patient recommendations, or treatment plans.
- **Container Environment**: The container specification is verified via static analysis; live container builds require a host Docker daemon.

---

## Technical Documentation

- [**System Architecture Reference**](docs/ARCHITECTURE.md): Exhaustive 30-section technical specification of all subsystems, models, algorithms, and failure modes.
- [**Empirical Evaluation Report**](docs/EVALUATION.md): Benchmark results, metric definitions (Recall@k, nDCG@k, Citation Validity, Abstention Accuracy), and reproducibility commands.
- [**Interviewer & Demo Guide**](docs/DEMO.md): Step-by-step walkthrough for live demonstrations, technical interviews, and sample queries.

---

## Code Quality & Verification

ClinSearch maintains strict engineering standards:

```bash
# Code Formatting Check
uv run ruff format --check .

# Linting
uv run ruff check .

# Static Type Verification
uv run mypy src tests

# Test Suite with Coverage Enforcement (655 tests, >=90% coverage)
uv run pytest --cov=clinsearch --cov-report=term-missing --cov-fail-under=90
```
