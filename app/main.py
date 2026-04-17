"""
app/main.py
-----------
FastAPI application factory and entry point.

Startup sequence:
  1. Load settings and configure structured logging.
  2. Register middleware (CORS, request-ID, timing).
  3. Mount API router.
  4. Run startup checks (ChromaDB, optional ES ping).
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.ingestion.elasticsearch_client import get_elasticsearch_client
from rag.vector_store import get_vector_store

# Initialise logging BEFORE anything else logs
setup_logging()
logger = get_logger(__name__)
settings = get_settings()


# =============================================================================
# Lifespan (startup / shutdown)
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Runs startup checks and cleans up resources on shutdown.
    """
    # ── Startup ──────────────────────────────────────────────────────────────
    logger.info(
        "application_starting",
        name=settings.app_name,
        version=settings.app_version,
        env=settings.app_env,
    )

    # Warm up ChromaDB
    vector_store = get_vector_store()
    if vector_store.is_healthy():
        incident_count = vector_store.count()
        logger.info("chromadb_ready", incident_count=incident_count)
        if incident_count == 0:
            logger.warning(
                "knowledge_base_empty",
                hint="Run: python scripts/ingest_incidents.py to populate the RAG store",
            )
    else:
        logger.warning("chromadb_unavailable", hint="Analysis will run without RAG context")

    # Ping Elasticsearch (non-blocking)
    es_client = get_elasticsearch_client()
    es_ok = await es_client.ping()
    if es_ok:
        logger.info("elasticsearch_reachable", url=settings.elasticsearch_url)
    else:
        logger.info(
            "elasticsearch_unreachable",
            hint="Elasticsearch optional – pipeline will use provided logs only",
        )

    logger.info("application_ready", host=settings.app_host, port=settings.app_port)

    yield  # ← application runs here

    # ── Shutdown ─────────────────────────────────────────────────────────────
    logger.info("application_shutting_down")
    await es_client.close()
    logger.info("application_stopped")


# =============================================================================
# App factory
# =============================================================================

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    app = FastAPI(
        title=settings.app_name,
        description=(
            "Production-ready AI-powered root cause analysis engine for "
            "distributed systems.  Combines log processing, anomaly detection, "
            "and RAG-augmented LLM analysis."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── Middleware ────────────────────────────────────────────────────────────

    # CORS – open in development, restrict in production
    origins = ["*"] if settings.is_development else [settings.api_base_url]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request-ID & timing middleware
    @app.middleware("http")
    async def add_request_metadata(request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start = time.perf_counter()

        # Attach request ID to structlog context for this request
        import structlog
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        elapsed = round((time.perf_counter() - start) * 1000, 1)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-ms"] = str(elapsed)

        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=elapsed,
        )
        return response

    # ── Global exception handler ──────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(
            "unhandled_exception",
            path=request.url.path,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": str(exc)},
        )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(router, prefix="/api/v1")

    # Root redirect to docs
    @app.get("/", include_in_schema=False)
    async def root():
        return {"message": f"{settings.app_name} v{settings.app_version}", "docs": "/docs"}

    return app


# =============================================================================
# Entry point
# =============================================================================

app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.is_development,
        log_level=settings.app_log_level.lower(),
    )