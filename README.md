<div align="center">

# 🔬 ClinSearch

### Ask the literature. Read the evidence.

**Hybrid PubMed search, MedCPT reranking, and answers where every claim points to the passage that supports it.**

[![CI](https://github.com/iamnikhil-adev/ClinSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/iamnikhil-adev/ClinSearch/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-706-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-92.6%25-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
<br/>
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/Vector%20Index-FAISS-00599C.svg)](https://github.com/facebookresearch/faiss)
[![MedCPT](https://img.shields.io/badge/Encoders-MedCPT-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/ncbi/MedCPT-Query-Encoder)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/types-mypy%20strict-2A6DB2.svg)](https://mypy.readthedocs.io/)

[Quickstart](#-quickstart) ·
[How it works](#-how-it-works) ·
[Benchmarks](#-benchmarks) ·
[CLI](#-command-line) ·
[API](#-rest-api) ·
[Docs](#-documentation)

<br/>

<img src="docs/images/desktop-light-home.png" alt="ClinSearch home screen with the question box, answer mode and passage controls, and the DNA helix" width="900"/>

</div>

---

## ✨ Why ClinSearch

Most "chat with PubMed" demos wrap a framework around a vector store and hope the model behaves. ClinSearch is built from first principles in plain Python, so every stage can be read, tested and measured on its own.

<table>
<tr>
<td width="33%" valign="top">

### 🔎 Hybrid retrieval
Dense **MedCPT** embeddings in **FAISS** plus lexical **BM25**, fused with **Reciprocal Rank Fusion** and reranked by the **MedCPT cross-encoder**.

</td>
<td width="33%" valign="top">

### 📎 Claim-level citations
Every sentence of an answer is a claim that cites evidence IDs (`E1`, `E2`, …). A validator rejects any citation that wasn't actually retrieved.

</td>
<td width="33%" valign="top">

### 🛑 Knows when to stop
When evidence is missing, or the question asks for medical advice, ClinSearch **abstains** instead of inventing an answer.

</td>
</tr>
<tr>
<td valign="top">

### 🧾 Provable provenance
Indexes are bound to a SHA-256 digest of an immutable corpus snapshot. Every index file is checksummed before it loads.

</td>
<td valign="top">

### 📴 Runs offline
A bundled demo corpus and prebuilt index seed in seconds with **zero** network calls and **zero** model downloads.

</td>
<td valign="top">

### 🖥️ Three front doors
One service facade behind a **CLI**, a **FastAPI** REST API and a no-build **vanilla JS** dashboard with light and dark themes.

</td>
</tr>
</table>

---

## 📸 See it in action

<div align="center">

<img src="docs/images/desktop-dark-answer.png" alt="Answer view in dark mode: a grounded answer with citation badges, a claim verification table, and the evidence panel with PubMed links and scores" width="900"/>

<sub><b>Answer view (dark theme).</b> The answer on the left, each claim checked against its sources, and the cited passages on the right with PMIDs and relevance scores. Shown with example data.</sub>

<br/><br/>

<img src="docs/images/mobile-light-home.png" alt="Mobile home screen, light theme" width="240"/>
&nbsp;&nbsp;
<img src="docs/images/mobile-dark-home.png" alt="Mobile home screen, dark theme" width="240"/>
&nbsp;&nbsp;
<img src="docs/images/mobile-dark-answer.png" alt="Mobile answer view, dark theme" width="240"/>

<sub><b>Fully responsive.</b> Home in light and dark, and the answer view on a phone.</sub>

</div>

---

## 📊 By the numbers

| | Metric | Value |
| :-: | :--- | ---: |
| 🧪 | Automated tests | **706** across 54 test files |
| ✅ | Line + branch coverage | **92.6 %** (CI gate: 90 %) |
| 🐍 | Python source | **97 modules**, ~15,100 lines |
| 🎨 | Dashboard (HTML / CSS / JS) | ~4,000 lines, no build step |
| 📚 | Bundled demo corpus | **25** peer-reviewed COVID-19 trial articles → **114** chunks |
| 🏆 | Best SciFact nDCG@10 (hybrid RRF) | **0.7176** on 300 queries, 5,183 abstracts |
| 🎯 | Best SciFact Recall@100 (hybrid RRF) | **0.9693** |
| ⚡ | First-stage query latency on CPU | **≈ 44 ms** per query |
| 🧰 | CLI subcommands | **11** |
| 🌐 | REST endpoints | **4** |

---

## 🧠 How it works

### The pipeline at a glance

```mermaid
flowchart TD
    Q([❓ Question]):::q --> QE[MedCPT<br/>Query Encoder]
    Q --> TOK[Biomedical<br/>Tokenizer]
    QE --> D[(FAISS<br/>IndexFlatIP)]
    TOK --> L[(BM25<br/>Inverted Index)]
    D --> RRF{{Reciprocal Rank<br/>Fusion k=60}}
    L --> RRF
    RRF --> CE[MedCPT<br/>Cross-Encoder]
    CE --> EV[Evidence Packer<br/>E1 … En]
    EV --> GEN[Answer Engine<br/>Extractive · Gemini · Qwen2.5]
    GEN --> VAL[/Citation Validator<br/>+ Abstention Gate/]
    VAL -->|grounded| A([✅ Cited answer]):::ok
    VAL -->|insufficient| X([🛑 Abstain]):::stop

    classDef q fill:#FDE7DA,stroke:#C2410C,color:#7C2D12
    classDef ok fill:#DCFCE7,stroke:#15803D,color:#14532D
    classDef stop fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

### Layered architecture

```mermaid
flowchart TD
    subgraph DATA["🗂️ Data layer"]
        PM[PubMed Entrez API] --> ING[Ingest pipeline]
        ING --> CORP[(Document corpus)]
        CORP --> SNAP[Immutable snapshot<br/>SHA-256 digest]
        SNAP --> CHUNK[Structure-aware chunking]
    end

    subgraph INDEX["📇 Indexing layer"]
        CHUNK --> ENC[MedCPT Article Encoder]
        CHUNK --> BM[BM25 builder]
        ENC --> FA[(FAISS)]
        BM --> LX[(Lexical index)]
        FA --> REPO[(Checksummed index repo)]
        LX --> REPO
    end

    subgraph SERVE["🚪 Service layer"]
        CLI[CLI] --> FAC[ClinSearchAppService]
        API[FastAPI] --> FAC
        UI[Web dashboard] --> API
    end

    subgraph RAG["🧪 Retrieval + generation"]
        FAC --> RET[Hybrid retrieval + rerank]
        RET --> PACK[Evidence packing + token budget]
        PACK --> LLM[Answer engine]
        LLM --> PARSE[Strict JSON claim parser]
        PARSE --> CHECK[Citation validation + abstention]
    end

    REPO --> RET
```

### What happens when you press **Ask**

```mermaid
sequenceDiagram
    autonumber
    actor U as You
    participant UI as Dashboard
    participant API as FastAPI
    participant S as AppService
    participant R as Retrieval
    participant G as Answer engine
    participant V as Validator

    U->>UI: Type a clinical question
    UI->>API: POST /api/v1/ask
    API->>S: ask(question, top_k, mode)
    S->>R: dense + BM25 search
    R->>R: RRF fusion, cross-encoder rerank
    R-->>S: ranked passages
    S->>G: question + evidence E1…En
    G-->>S: JSON claims with citations
    S->>V: check every citation
    alt every claim is supported
        V-->>UI: grounded answer + evidence
    else evidence is missing or unsafe
        V-->>UI: abstention notice
    end
```

### Answer modes

| Mode | Engine | Network | Typical speed | Best for |
| :--- | :--- | :---: | :--- | :--- |
| **Fast** (default) | Offline extractive answers built from retrieved passages, no LLM | None | Instant after retrieval | Demos, CI, laptops |
| **Real** + `GEMINI_API_KEY` | Gemini | Google API | A few seconds | Fluent answers on a CPU host |
| **Real** (no key) | Local `Qwen2.5-1.5B-Instruct`, greedy decoding | Model download once | About a minute or more on CPU | Fully local generation |

---

## 🏆 Benchmarks

Measured on the public **[BEIR SciFact](https://github.com/beir-cellar/beir)** benchmark: **300** test queries over **5,183** scientific abstracts, document-level TREC metrics, 10 CPU threads.

| Configuration | nDCG@10 | Recall@100 | MRR@10 | Latency / query |
| :--- | :---: | :---: | :---: | :---: |
| BM25 only | 0.6647 | 0.8892 | 0.6328 | 43.78 ms |
| Dense only (MedCPT + FAISS) | 0.7103 | 0.9610 | 0.6713 | 41.92 ms |
| 🥇 **Hybrid RRF (k = 60)** | **0.7176** | **0.9693** | **0.6855** | 43.59 ms |

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#C2410C"}}}}%%
xychart-beta
    title "SciFact nDCG@10 (higher is better)"
    x-axis ["BM25", "Dense (MedCPT)", "Hybrid RRF"]
    y-axis "nDCG@10" 0.60 --> 0.75
    bar [0.6647, 0.7103, 0.7176]
```

**What this shows**

- 📈 Hybrid RRF beats BM25 by **+0.0529 nDCG@10** and **+0.0801 Recall@100**, and beats dense-only on every metric.
- 🎯 The BM25 baseline (0.6647) lines up with published BEIR SciFact numbers, which confirms the evaluation harness.
- ⏱️ First-stage retrieval runs at ≈ 23 queries per second on CPU. The cross-encoder reranker is about **380× slower** on CPU (≈ 16.5 s per query for 30 candidates), so it pays off most with a GPU.

On the bundled grounding benchmark (1 answerable and 2 unanswerable questions), citation validity, coverage, relevance, claim support precision and abstention accuracy all measure **1.00**. It is a small regression fixture, not a claim about arbitrary corpora. Full details are in **[docs/EVALUATION.md](docs/EVALUATION.md)**.

---

## 🚀 Quickstart

> **Requires** Python 3.14 and [`uv`](https://github.com/astral-sh/uv).

```bash
# 1. Clone and install
git clone https://github.com/iamnikhil-adev/ClinSearch.git
cd ClinSearch
uv sync --python 3.14 --extra dev

# 2. Seed the offline demo corpus and index (0 network calls, 0 model downloads)
uv run clinsearch demo-seed

# 3. Launch the dashboard and REST API
uv run clinsearch serve --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** and try *"Does nirmatrelvir reduce the risk of severe COVID-19?"*

```mermaid
flowchart LR
    A["uv sync"] --> B["clinsearch demo-seed<br/>25 docs · 114 chunks"] --> C["clinsearch serve"] --> D["🌐 localhost:8000"]
```

> [!NOTE]
> Searching downloads the pinned MedCPT query encoder and cross-encoder from Hugging Face on first use (about 1.5 GB of RAM once loaded). Seeding the demo needs no network at all.

### 🐳 Docker

```bash
docker build -t clinsearch .
docker run --rm -p 8000:8000 clinsearch
```

The image uses Python 3.14 and CPU-only PyTorch, bakes the MedCPT models in at build time, and seeds the demo corpus on start. See **[docs/DEPLOY.md](docs/DEPLOY.md)** for automatic deploys to a Hugging Face Space.

---

## 💻 Command line

| Command | What it does |
| :--- | :--- |
| `clinsearch demo-seed` | Install the bundled corpus and prebuilt index offline |
| `clinsearch serve` | Start the REST API and dashboard |
| `clinsearch search "…"` | Hybrid search with cross-encoder reranking |
| `clinsearch ask "…"` | Evidence-grounded question answering |
| `clinsearch eval` | Run retrieval or RAG benchmarks |
| `clinsearch ingest` / `corpus ingest` | Pull PubMed articles by query or PMID |
| `clinsearch index build` | Build a snapshot-bound hybrid index |
| `clinsearch info` / `config-check` / `version` | Inspect the runtime and settings |

```bash
uv run clinsearch search "Paxlovid efficacy in high-risk outpatients" --top-k 5
uv run clinsearch ask "What was the primary endpoint of the EPIC-HR trial?" --mode mock --json
uv run clinsearch eval --mode rag
```

---

## 🌐 REST API

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/health` | Status, version, index ID and device. Loads no model weights. |
| `GET` | `/api/v1/stats` | Chunk counts, index metadata and model state |
| `POST` | `/api/v1/search` | Hybrid search: `{"query": "...", "top_k": 5}` |
| `POST` | `/api/v1/ask` | Grounded answer: `{"question": "...", "top_k": 5, "mode": "mock"}` |

<details>
<summary><b>Example <code>/api/v1/ask</code> request and response</b></summary>

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the efficacy of nirmatrelvir/ritonavir in EPIC-HR?", "top_k": 3, "mode": "mock"}'
```

```json
{
  "answer": "Nirmatrelvir plus ritonavir reduced COVID-19-related hospitalization or death by 89% in high-risk outpatients. [E1]",
  "claims": [
    {
      "claim_id": "C1",
      "text": "Nirmatrelvir plus ritonavir reduced COVID-19-related hospitalization or death by 89% in high-risk outpatients.",
      "citations": ["E1"]
    }
  ],
  "evidence": [
    {
      "evidence_id": "E1",
      "document_id": "35172054",
      "text": "Among high-risk outpatients with Covid-19, treatment with nirmatrelvir plus ritonavir resulted in an 89% lower risk ...",
      "retrieval_rank": 1,
      "source_stage": "reranked"
    }
  ],
  "insufficient_evidence": false,
  "abstention_type": "none"
}
```

</details>

---

## 🧱 Tech stack

| Layer | Technology | Guarantee |
| :--- | :--- | :--- |
| Domain models | Pydantic v2 | Frozen models, extra fields forbidden |
| Snapshots | SHA-256 digest | Indexes only build on verified snapshots |
| Dense retrieval | MedCPT Article + Query encoders, FAISS `IndexFlatIP` | Pinned revisions, exact inner-product search |
| Lexical retrieval | Okapi BM25 (`k1 = 1.5`, `b = 0.75`) | Tokenizer keeps clinical abbreviations and gene symbols |
| Fusion | Reciprocal Rank Fusion (`k = 60`) | Deterministic tie-break on `(-score, chunk_id)` |
| Reranking | MedCPT Cross-Encoder | Raw logits used as the ranking signal |
| Generation | Extractive · Gemini · Qwen2.5-1.5B-Instruct | `temperature = 0` for Qwen |
| API | FastAPI + Uvicorn | `/health` never loads model weights |
| Frontend | Vanilla HTML / CSS / JS | No npm, no build step |
| Packaging | `uv` + Hatchling, Docker | Demo data verified inside the built wheel |

### Where the code lives

```mermaid
pie showData
    title Python source lines by package
    "data (ingest, corpus, chunking, embeddings, indexes)" : 8279
    "generation" : 1778
    "evaluation" : 1748
    "retrieval" : 891
    "service" : 451
    "api" : 383
    "reranking" : 298
    "demo" : 276
    "core" : 198
```

---

## ⚠️ Safety and scope

> [!IMPORTANT]
> **ClinSearch is a literature research-support tool. It is not a diagnostic, treatment or clinical decision-making system.**
>
> - **Attributed:** every statement is drawn from retrieved passages and its citations are checked.
> - **Abstains:** when evidence is missing, contradictory or insufficient, it says so instead of answering.
> - **Needs oversight:** outputs summarise published literature and must be verified by qualified professionals before informing any clinical decision.

**Known limits**

- The demo corpus covers 25 COVID-19 antiviral trials. Questions outside that domain score low and usually trigger abstention.
- Local Qwen generation on CPU is slow. Use Fast mode or set `GEMINI_API_KEY` for quick answers.
- The cross-encoder is the slowest stage on CPU and benefits most from a GPU.

---

## 🧪 Quality checks

```bash
uv run ruff format --check .   # formatting
uv run ruff check .            # linting
uv run mypy src tests          # strict type checking
uv run pytest --cov=clinsearch --cov-fail-under=90   # 706 tests, 92.6% coverage
```

CI runs all four on every push and pull request to `main`.

---

## 📖 Documentation

| Guide | What's inside |
| :--- | :--- |
| 🏗️ [Architecture reference](docs/ARCHITECTURE.md) | 30 sections covering every subsystem, algorithm and failure mode |
| 📏 [Evaluation report](docs/EVALUATION.md) | Metric definitions, SciFact ablation and how to reproduce it |
| 🎤 [Demo guide](docs/DEMO.md) | A step-by-step walkthrough with sample queries |
| ☁️ [Deployment](docs/DEPLOY.md) | Docker image and Hugging Face Space setup |

---

## 📄 License

Released under the **[MIT License](LICENSE)**. © 2026 Nikhil Chandwani.

<div align="center">
<sub>Built with MedCPT, FAISS, FastAPI and a lot of PubMed abstracts.</sub>
</div>
