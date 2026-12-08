"""FastAPI application factory and lifecycle management for ClinSearch."""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from clinsearch import __version__
from clinsearch.api.routes import router
from clinsearch.core.config import Settings, get_settings
from clinsearch.data.embeddings.exceptions import ModelLoadError as EmbeddingModelLoadError
from clinsearch.data.indexing.exceptions import (
    IncompatibleIndexError,
    IndexIntegrityError,
    IndexNotFoundError,
)
from clinsearch.generation.exceptions import (
    ContextOverflowError,
    GenerationError,
    MalformedOutputError,
)
from clinsearch.reranking.exceptions import ModelLoadError as RerankerModelLoadError
from clinsearch.retrieval.exceptions import IncompatibleQueryError
from clinsearch.service.app_service import ClinSearchAppService

logger = logging.getLogger("clinsearch.api")


def _sanitize_message(exc: Exception, default_msg: str) -> str:
    """Sanitize exception message to avoid exposing raw paths or internal stack details."""
    msg = str(exc)
    if not msg or any(sep in msg for sep in ("/", "\\", "Path(", "File ", ".py")):
        return default_msg
    return msg


def create_app(
    service: ClinSearchAppService | None = None,
    index_id: str | None = None,
    index_dir: Path | None = None,
    generation_mode: Literal["real", "mock"] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure ClinSearch FastAPI application instance.

    Guarantees:
    - Verified index loading and chunk alignment during startup.
    - Deterministic startup failure if index is missing, corrupt, or incompatible.
    - Zero neural weight loading during startup, unless settings.warmup asks for a
      background warm-up (which never blocks startup).
    - Single ClinSearchAppService attached to app.state.service.
    """
    effective_settings = settings or get_settings()
    if service is None:
        service = ClinSearchAppService(
            index_id=index_id,
            index_dir=index_dir,
            generation_mode=generation_mode,
            settings=effective_settings,
        )

    warmup_level = effective_settings.warmup
    warm_service = service

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if warmup_level != "none":
            # Background thread: the server accepts requests (and /health) immediately while
            # weights load; requests that arrive first wait on the service's load locks.
            def _warm() -> None:
                try:
                    warm_service.warm_up(warmup_level)
                    logger.info("Model warm-up complete (%s).", warmup_level)
                except Exception:
                    logger.exception("Model warm-up failed; models will load on first use.")

            threading.Thread(target=_warm, name="clinsearch-warmup", daemon=True).start()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="ClinSearch API",
        version=__version__,
        description="Biomedical Literature Retrieval and Evidence-Grounded Generation API",
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.state.service = service

    # 1. Exception Handlers matching approved M5.3 error mapping
    @app.exception_handler(IndexNotFoundError)
    async def handle_index_not_found(_request: Request, exc: IndexNotFoundError) -> JSONResponse:
        logger.warning("Index not found: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "detail": _sanitize_message(exc, "Requested index was not found."),
                "error_type": "IndexNotFoundError",
            },
        )

    @app.exception_handler(IncompatibleQueryError)
    async def handle_incompatible_query(
        _request: Request, exc: IncompatibleQueryError
    ) -> JSONResponse:
        logger.warning("Incompatible query: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "detail": _sanitize_message(
                    exc, "Query format or length is incompatible with retrieval pipeline."
                ),
                "error_type": "IncompatibleQueryError",
            },
        )

    @app.exception_handler(ContextOverflowError)
    async def handle_context_overflow(_request: Request, exc: ContextOverflowError) -> JSONResponse:
        logger.warning("Context overflow: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "detail": _sanitize_message(
                    exc, "Retrieved context exceeds model context window limit."
                ),
                "error_type": "ContextOverflowError",
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.info("Validation error on %s: %s", _request.url.path, exc)
        return JSONResponse(
            status_code=422,
            content={
                "detail": str(exc),
                "error_type": "RequestValidationError",
            },
        )

    @app.exception_handler(MalformedOutputError)
    async def handle_malformed_output(_request: Request, exc: MalformedOutputError) -> JSONResponse:
        logger.error("Malformed output error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "detail": _sanitize_message(
                    exc, "Generation output failed structural or schema validation."
                ),
                "error_type": "MalformedOutputError",
            },
        )

    @app.exception_handler(GenerationError)
    async def handle_generation_error(_request: Request, exc: GenerationError) -> JSONResponse:
        logger.error("Generation error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "detail": _sanitize_message(exc, "Generation provider failed to produce response."),
                "error_type": "GenerationError",
            },
        )

    @app.exception_handler(EmbeddingModelLoadError)
    @app.exception_handler(RerankerModelLoadError)
    async def handle_model_load_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.critical("Model load failure: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Neural model weights could not be loaded or initialized.",
                "error_type": "ModelLoadError",
            },
        )

    @app.exception_handler(IndexIntegrityError)
    @app.exception_handler(IncompatibleIndexError)
    async def handle_index_integrity_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.critical("Index integrity or compatibility failure: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Index integrity or compatibility verification failed.",
                "error_type": type(exc).__name__,
            },
        )

    @app.exception_handler(Exception)
    async def handle_generic_exception(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled internal server exception: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred.",
                "error_type": "InternalServerError",
            },
        )

    # 2. Mount API Routes
    app.include_router(router)

    # 3. Mount Static UI assets and Root HTML
    static_dir = Path(__file__).resolve().parent.parent / "ui" / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_dashboard() -> FileResponse:
            return FileResponse(static_dir / "index.html", media_type="text/html")

    return app
