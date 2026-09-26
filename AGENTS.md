ClinSearch — AI Engineering Rules
Project Identity

ClinSearch is a serious biomedical information retrieval and Generative AI engineering project designed as a portfolio project for an NLP / ML / Generative AI engineering internship.

The project is intentionally engineered as an end-to-end system rather than a simple LLM wrapper.

Primary programming language: Python.

Core Engineering Principles
Prefer clear, maintainable Python over clever abstractions.
Use type hints throughout the codebase.
Use Pydantic for validated data models and API boundaries.
Keep modules small and focused.
Maintain strict separation between:
data ingestion
preprocessing
storage
indexing
retrieval
reranking
generation
evaluation
API
UI
infrastructure
Never hardcode credentials, API keys, tokens, passwords, or connection strings.
Use environment variables and configuration objects.
Never commit .env files containing secrets.
Every non-trivial feature must have tests.
Never claim functionality works without actually running the appropriate test or verification.
Never fabricate evaluation results.
Never fabricate datasets or benchmark numbers.
Preserve reproducibility of ML experiments.
Record model names, model versions, parameters and relevant configuration for experiments.
Prefer explicit code over excessive framework magic.
Avoid giant files and giant functions.
Avoid circular dependencies.
Avoid global mutable state.
Never silently swallow exceptions.
Use structured logging where appropriate.
Use meaningful error messages.
Keep research experiments separate from production application code.
AI / ML Engineering Principles

ClinSearch must distinguish between:

Retrieval quality

How well the system finds relevant documents.

Generation quality

How accurately the language model answers using the retrieved material.

Grounding

Whether generated claims are supported by retrieved evidence.

These must be evaluated separately.

The project should support measurement such as:

Recall@k
Precision@k
MRR
nDCG where appropriate
citation correctness
groundedness / faithfulness
answer quality
latency
retrieval failure rate

The system must maintain a versioned evaluation dataset.

Whenever the retrieval architecture changes, experiments should be reproducible.

Biomedical Safety

ClinSearch is an information-retrieval and research-support system.

It must NOT be presented as:

an autonomous diagnostic system
a treatment recommendation engine
a replacement for clinicians
a system that makes medical decisions

User-facing language must clearly communicate the limitations of generated biomedical information.

When evidence is insufficient, the system should be capable of abstaining rather than inventing an answer.

Development Workflow

For substantial tasks, always follow:

Phase A — Explore

Before modifying files:

inspect the repository
inspect relevant existing code
identify dependencies
identify architectural implications
identify risks

Do not modify unrelated files.

Phase B — Plan

Provide:

implementation approach
exact files to create/change
interfaces
dependencies
testing strategy
verification criteria
risks

Do not implement until the plan is approved.

Phase C — Implement

Implement only the agreed scope.

Keep production code modular.

Add tests with the feature.

Phase D — Verify

Run:

unit tests
relevant integration tests
static checks
formatting/linting
application-level verification where appropriate

Do not report success without actual verification.

Phase E — Report

After execution report:

files changed
functionality implemented
commands executed
tests executed
results
unresolved issues
known limitations
recommended next step
Dependency Policy

Before introducing a major dependency:

Explain why it is needed.
Confirm that it solves an actual project requirement.
Prefer well-maintained libraries with official documentation.
Avoid adding frameworks merely because they are popular.
Keep dependencies minimal.

Core retrieval, ranking and evaluation logic should remain understandable from the source code even when external libraries are used.

Git Policy

Use meaningful commits.

Examples:

chore: initialize python project
feat: add pubmed ingestion
feat: add bm25 retrieval
feat: add dense retrieval
feat: add hybrid retrieval
feat: add cross encoder reranking
feat: add rag generation
test: add retrieval evaluation
feat: add api
feat: add streamlit interface

Do not make one giant commit containing the entire project.

Code Quality

Prefer:

explicit names
type annotations
docstrings for public interfaces
deterministic behavior where practical
dependency injection where useful
configuration objects
reusable services
testable pure functions

Avoid:

magic constants
hidden side effects
duplicated logic
unnecessary global state
unexplained abbreviations
commented-out dead code
TODOs used to hide unfinished required functionality
Agent Behavior

Do NOT respond to a large request by generating the entire application immediately.

For major tasks:

Explore.
Explain.
Plan.
Wait for approval.
Implement.
Test.
Report.

If requirements are technically ambiguous, identify the ambiguity and recommend a concrete approach rather than silently guessing.

Never fabricate successful commands, test results or evaluation metrics.