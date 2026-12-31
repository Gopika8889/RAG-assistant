"""FastAPI application factory, lifespan setup, and request middleware."""

import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse

from app.api.admin import router as admin_router
from app.api.ask import router as ask_router
from app.api.auth import router as auth_router
from app.api.health import router as health_router
from app.core.config import Settings, get_settings
from app.core.dependencies import get_app_settings
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.db.session import create_db_engine, create_session_factory, init_db
from app.generation.llm import build_llm_client
from app.guardrails.hallucination import build_hallucination_checker
from app.guardrails.pii import build_pii_redactor, install_log_pii_redactor
from app.retrieval.retriever import Retriever

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    engine = create_db_engine(resolved_settings.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncGenerator[None, None]:
        init_db(engine)

        pii_redactor = build_pii_redactor()
        if resolved_settings.app_env != "test":
            install_log_pii_redactor(pii_redactor)
        llm_client = build_llm_client(resolved_settings)
        hallucination_checker = build_hallucination_checker(
            resolved_settings.hallucination_method,
            llm_client=llm_client,
            nli_model=resolved_settings.nli_model,
            nli_threshold=resolved_settings.nli_entailment_threshold,
        )

        retriever = None
        chroma_dir = Path(resolved_settings.chroma_persist_dir)
        if resolved_settings.app_env != "test" and chroma_dir.exists():
            try:
                retriever = Retriever.from_settings(resolved_settings)
            except Exception as exc:
                logger.warning(
                    "Could not initialize ChromaDB retriever at startup",
                    extra={"extra_fields": {"error": str(exc)}},
                )

        app_instance.state.pii_redactor = pii_redactor
        app_instance.state.llm_client = llm_client
        app_instance.state.hallucination_checker = hallucination_checker
        app_instance.state.retriever = retriever

        logger.info(
            "Application startup complete",
            extra={
                "extra_fields": {
                    "environment": resolved_settings.app_env,
                    "pii_backend": pii_redactor.backend_name,
                    "llm_backend": resolved_settings.llm_backend,
                    "retriever_ready": retriever is not None,
                }
            },
        )
        yield
        engine.dispose()
        logger.info("Application shutdown complete")

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.dependency_overrides[get_app_settings] = lambda: resolved_settings

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            request_id_ctx.reset(token)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP request completed",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": elapsed_ms,
                    "request_id": req_id,
                }
            },
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled application error",
            extra={"extra_fields": {"request_id": req_id}},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "request_id": req_id},
        )

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(ask_router)
    app.include_router(admin_router)

    return app
