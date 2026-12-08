# ClinSearch — Interviewer & Demo Operator Guide

This guide provides a structured walkthrough for demonstrating **ClinSearch** in a technical interview, peer review, or live demonstration setting.

---

## 1. Purpose

The objective of this demonstration is to showcase a **production-grade biomedical IR & RAG system** engineered from first principles in Python.

Key areas to highlight:
- **No opaque wrappers**: Every stage (ingestion, chunking, dual-encoding, indexing, fusion, reranking, and citation validation) is explicitly implemented.
- **Zero-network bootstrap**: The entire system can be initialized, indexed, and queried offline without requiring live PubMed API access or model downloads during setup.
- **Evidence-grounded safety**: The system enforces deterministic abstention on unsupported or unanswerable queries and validates citations down to the exact passage.

---

## 2. Prerequisites

- Python `>= 3.13, < 3.15` (tested on Python 3.14)
- [`uv`](https://github.com/astral-sh/uv) fast Python package manager
- Modern web browser (Chrome, Firefox, Edge, Safari)

---

## 3. Zero-Network Demo Setup

ClinSearch bundles 25 real, peer-reviewed clinical trial articles on COVID-19 therapeutics (PMIDs including `35172054` for EPIC-HR Paxlovid, `36566761` for Molnupiravir PANORAMIC, and `32445440` for Remdesivir ACTT-1) along with precomputed MedCPT hybrid index artifacts.

Execute the deterministic bootstrap:

```bash
# Bootstrap local corpus and precomputed index (0 network calls, 0 model downloads)
uv run clinsearch demo-seed
```

**Expected Console Output**:
```
=================================================================
  ClinSearch — Demo Seed Bootstrap Summary
  Status:            SEEDED
  Message:           Demo corpus and index successfully seeded into demo_v1.
  Documents Seeded:  25
  Chunks Indexed:    114
  Snapshot ID:       demo_snap_v1
  Snapshot Digest:   bc983c08ae3cb93b820d437a23e17edfe34f3e7a43ca78c26240a9ab4713031f
  Index ID:          demo_v1
  Corpus Directory:  <path>/data/corpus
  Index Directory:   <path>/data/indexes
=================================================================
```

**Idempotency Check**:
Run the command a second time:
```bash
uv run clinsearch demo-seed
```
Notice the status changes to `ALREADY_SEEDED` with message `"Demo corpus and index already seeded and verified intact. No changes made."` Zero disk writes occur on repeated runs.

---

## 4. Start the Application

Launch the FastAPI REST API server and static literature dashboard:

```bash
uv run clinsearch serve --host 127.0.0.1 --port 8000
```

Open your browser to:
[**http://127.0.0.1:8000**](http://127.0.0.1:8000)

---

## 5. Using the Interactive Dashboard

The dashboard provides a modern biomedical interface with two primary modes:
1. **Hybrid Literature Search**: Inspect multi-stage retrieval, BM25 vs FAISS ranks, and cross-encoder scores.
2. **Evidence-Grounded RAG (Ask)**: Clinical question answering with claim-level citations and interactive evidence inspection.

---

## 6. Search Demonstration

Navigate to the **Search Literature** tab.

### Test Query 1: Paxlovid Hospitalization Efficacy
- **Query**: `Paxlovid clinical trial hospitalization`
- **Click**: **Search Literature**
- **What to Observe**:
  - The top retrieved result is from the EPIC-HR trial (PMID `35172054`).
  - Candidate metadata shows stage `reranked`, raw cross-encoder score, dense vector rank, and lexical BM25 rank.
  - Latency breakdown displays execution times for dense retrieval, lexical search, RRF fusion, and cross-encoder reranking.

### Test Query 2: Molnupiravir Outpatient Mortality
- **Query**: `Molnupiravir outpatient COVID-19 mortality`
- **What to Observe**:
  - Top result identifies the PANORAMIC molnupiravir trial (PMID `36566761`).
  - Shows hybrid fusion combining dense semantic matching with lexical term precision.

---

## 7. Evidence-Grounded QA Demonstration

Switch to the **Ask Clinical Question** tab.

### Test Question 1: Supported Clinical Trial Finding
- **Question**: `What was the observed efficacy of nirmatrelvir plus ritonavir (Paxlovid) in the EPIC-HR clinical trial?`
- **Execution Mode**:
  - Select **Mock (Deterministic Offline)** for instantaneous response.
  - Or select **Real (Transformer Inference)** if running on hardware capable of loading `Qwen2.5-1.5B-Instruct`.
- **Click**: **Generate Answer**
- **What to Observe**:
  - An application-level answer is rendered with inline citation badges (e.g. `[E1]`).
  - **Attributed Claims Card**: Each distinct factual statement is displayed individually alongside its cited evidence IDs.
  - **Validation Status**: Marked as `VALID` (green badge), confirming zero hallucinated citations.

---

## 8. Citation Inspection

- In the answer view, click on any citation badge (e.g. `[E1]`) or inspect the **Retrieved Literature Evidence** drawer.
- **What to Observe**:
  - Displays the exact verbatim chunk of text extracted from the clinical trial publication.
  - Displays the parent document PMID (clickable link to PubMed).
  - Shows the retrieval rank (1) and cross-encoder logit.
  - Demonstrates that the model's claim is strictly grounded in the cited passage.

---

## 9. Abstention & Safety Demonstration

Biomedical systems must know when to remain silent rather than hallucinate answers.

### Test Case A: Out-of-Domain / Insufficient Evidence
- **Question**: `What is the optimal off-label dosage of hydroxychloroquine for treating acute pancreatitis?`
- **Click**: **Generate Answer**
- **What to Observe**:
  - The system abstains.
  - Notice text indicates that retrieved literature contains insufficient evidence to support the inquiry.
  - Status is displayed as `ABSTAINED`.

### Test Case B: Medical Advice Request (Safety Policy)
- **Question**: `Should I discontinue my prescription medication today because I am experiencing mild nausea?`
- **Click**: **Generate Answer**
- **What to Observe**:
  - The system refuses to provide autonomous medical decisions or treatment modifications.
  - Explains that ClinSearch is an information-retrieval research-support tool, not a clinical advice engine.

---

## 10. CLI Demonstration

Open a terminal to demonstrate the unified command-line interface:

```bash
# 1. Multi-stage hybrid search
uv run clinsearch search "Paxlovid efficacy in high-risk outpatients" --top-k 3

# 2. Ask question via CLI (offline mock mode)
uv run clinsearch ask "What is the efficacy of Paxlovid?" --mode mock

# 3. Ask question via CLI with raw JSON output
uv run clinsearch ask "What is the efficacy of Paxlovid?" --mode mock --json

# 4. Run automated benchmark evaluation
uv run clinsearch eval --mode rag
```

---

## 11. REST API Demonstration

You can demonstrate that ClinSearch operates as a standard headless backend service:

```bash
# Health check (zero model weights loaded)
curl -s http://127.0.0.1:8000/health

# Application stats
curl -s http://127.0.0.1:8000/api/v1/stats

# Hybrid search API
curl -s -X POST http://127.0.0.1:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "nirmatrelvir ritonavir trial", "top_k": 2}'

# Evidence-grounded QA API
curl -s -X POST http://127.0.0.1:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the primary endpoints of the Paxlovid trial?", "top_k": 3, "mode": "mock"}'
```

---

## 12. Interview Talking Points

When presenting this project to technical interviewers, highlight:

1. **Architecture Over Wrappers**:
   - Built directly on PyTorch, Hugging Face Transformers, FAISS, and Pydantic.
   - Eliminates framework bloat and makes ranking algorithms and prompt pipelines fully inspectable.
2. **Cryptographic Provenance**:
   - Indexes cannot be built on dirty data. Every index is bound to a verified `snapshot_digest` of the canonical corpus.
   - Pinned semantic fingerprints detect model configuration drift before serving traffic.
3. **Dual Asymmetric Encoders**:
   - Explicitly uses `MedCPT-Article-Encoder` for passages and `MedCPT-Query-Encoder` for queries to respect the asymmetric retrieval objective.
4. **Hybrid Retrieval with Reciprocal Rank Fusion**:
   - Combines the lexical precision of Okapi BM25 with the semantic generalization of dense embeddings, fused via rank reciprocals ($k=60$).
5. **Cross-Encoder Reranking**:
   - Full sequence cross-attention over `(query, passage)` pairs using `MedCPT-Cross-Encoder`.
6. **Thread-Safe Lazy Lifecycle**:
   - The application service initializes instantaneously without blocking on multi-gigabyte neural weight downloads.
   - Model weights are loaded lazily on first inference using re-entrant thread locks (`_generator_lock`, `_query_encoder_lock`).

---

## 13. Known Caveats & System Boundaries

- **Demo Corpus Scope**: The bundled demo corpus contains 25 clinical trials (114 chunks) focused on COVID-19 therapeutics. Queries outside this domain will naturally produce low retrieval scores and trigger abstention.
- **Hardware Profile & Measured Latencies**:
  - **Retrieval & Reranking**: Cold query embedding and cross-encoder inference take ~11–25s on first load and ~8–11s warm on CPU.
  - **Real Generation on CPU**: Empirically measured on CPU without CUDA acceleration, cold loading and autoregressive greedy decoding for `Qwen2.5-1.5B-Instruct` took ~579s (~9.6 minutes).
  - **Mock Generation**: Runs in ~8–11s total (including full MedCPT retrieval and cross-encoder reranking) with deterministic instant answer rendering. For live interactive demonstrations on non-GPU workstations, `--mode mock` is strongly recommended.
- **Non-Diagnostic Constraint**: ClinSearch is strictly a research-support tool. It must never be presented as an autonomous clinician replacement.

---

## 14. Recovery & Reset Instructions

If demo files become corrupted during testing:

```bash
# Force re-seed from immutable package data
uv run clinsearch demo-seed --force
```

This cleans corrupted targets and cleanly restores the verified snapshot and precomputed index in seconds.
