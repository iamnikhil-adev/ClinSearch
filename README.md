# ClinSearch

A biomedical information retrieval and Generative AI research-support platform.

> [!IMPORTANT]
> **Biomedical Safety & Research Disclaimer**
> ClinSearch is an information-retrieval and research-support system designed to assist researchers and clinicians in literature exploration. It is **NOT** an autonomous diagnostic system, **NOT** a clinical decision-making engine, and **NOT** a treatment recommendation service. It must never be used as a substitute for professional medical judgment, advice, diagnosis, or treatment.

---

## Overview

ClinSearch is engineered from first principles as an end-to-end information retrieval and RAG system for biomedical literature. Rather than a superficial LLM wrapper, ClinSearch enforces strict separation between:

- Data ingestion & preprocessing
- Indexing & storage
- Hybrid retrieval (lexical BM25 + dense neural embeddings)
- Cross-encoder reranking
- Grounded generation & synthesis
- Rigorous retrieval & generation evaluation

---

## Getting Started

### Prerequisites

- Python `>= 3.13, < 3.15` (Recommended: Python 3.14)
- [`uv`](https://github.com/astral-sh/uv) fast Python package manager

### Installation

Clone the repository and install dependencies using `uv`:

```bash
# Clone the repository
git clone https://github.com/user/ClinSearch.git
cd ClinSearch

# Install project and development dependencies in an isolated virtual environment
uv sync --extra dev
```

### Environment Configuration

Copy the example environment template and customize if needed:

```bash
cp .env.example .env
```

---

## CLI Usage

ClinSearch provides a built-in CLI entry point:

```bash
# Display help and available subcommands
uv run clinsearch --help

# Show application version
uv run clinsearch version

# Show application metadata and runtime environment info
uv run clinsearch info

# Validate configuration loading and display active settings
uv run clinsearch config-check
```

---

## Development & Code Quality

ClinSearch maintains strict engineering standards:

```bash
# Check code formatting
uv run ruff format --check .

# Format code
uv run ruff format .

# Run linter
uv run ruff check .

# Static type checking
uv run mypy src tests

# Run test suite with coverage
uv run pytest --cov=clinsearch --cov-report=term-missing
```
