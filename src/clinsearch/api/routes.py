"""FastAPI REST routes for ClinSearch."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from clinsearch.api.models import (
    AskApiRequest,
    HealthResponse,
    SearchApiRequest,
    SearchApiResponse,
)
from clinsearch.generation.models import RagResponse
from clinsearch.service.app_service import ClinSearchAppService
from clinsearch.service.models import ApplicationStats

router = APIRouter()


def get_service(request: Request) -> ClinSearchAppService:
    """Extract application service instance from FastAPI app state."""
    return request.app.state.service  # type: ignore[no-any-return]


ServiceDep = Annotated[ClinSearchAppService, Depends(get_service)]


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Verify server health, active verified index, and resolved compute device.",
)
def get_health(service: ServiceDep) -> HealthResponse:
    """Return health status without loading neural model weights."""
    return HealthResponse(
        status="healthy",
        version=service.version,
        index_id=service.index_id,
        device=service.resolved_device,
    )


@router.get(
    "/api/v1/stats",
    response_model=ApplicationStats,
    summary="Application runtime statistics",
    description="Expose index size, chunk count, model loading state, and runtime device.",
)
def get_stats(service: ServiceDep) -> ApplicationStats:
    """Return application statistics without loading neural model weights."""
    return service.get_stats()


@router.post(
    "/api/v1/search",
    response_model=SearchApiResponse,
    summary="Multi-stage hybrid retrieval",
    description="Execute hybrid BM25 + dense retrieval with cross-encoder neural reranking.",
)
def search(
    payload: SearchApiRequest,
    service: ServiceDep,
) -> SearchApiResponse:
    """Execute hybrid search pipeline and attach passage text for each candidate."""
    result = service.search(query_text=payload.query, top_k=payload.top_k)
    records = service.resolver.resolve([c.chunk_id for c in result.candidates])
    passages = {chunk_id: record.text for chunk_id, record in records.items()}
    return SearchApiResponse(**result.model_dump(), passages=passages)


@router.post(
    "/api/v1/ask",
    response_model=RagResponse,
    summary="Evidence-grounded question answering",
    description=(
        "Retrieve evidence, rerank passages, and synthesize citation-grounded biomedical answers."
    ),
)
def ask(
    payload: AskApiRequest,
    service: ServiceDep,
) -> RagResponse:
    """Execute evidence-grounded RAG pipeline."""
    return service.ask(
        question=payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
    )
