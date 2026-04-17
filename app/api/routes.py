"""
app/api/routes.py
-----------------
FastAPI route handlers.

Endpoints:
  GET  /health            Liveness + dependency health check
  POST /analyze           Main analysis endpoint
  GET  /incidents         List all stored incidents
  POST /incidents         Add a new incident to the knowledge base
  GET  /scenarios         List available mock failure scenarios (dev helper)
"""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Query, status

from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.elasticsearch_client import get_elasticsearch_client
from app.ingestion.mock_log_generator import generate_mock_logs, generate_mock_metrics, list_scenarios
from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    ErrorResponse,
    HealthResponse,
    IncidentListResponse,
    PastIncident,
)
from app.services.analyzer_service import get_analyzer_service
from app.services.incident_service import get_incident_service
from rag.vector_store import get_vector_store

logger = get_logger(__name__)
router = APIRouter()
settings = get_settings()


# =============================================================================
# Health
# =============================================================================

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health_check() -> HealthResponse:
    """
    Liveness probe.  Checks connectivity to Elasticsearch and ChromaDB.
    Returns HTTP 200 even when external services are unreachable so that
    Kubernetes readiness probes do not pull the pod unnecessarily.
    """
    es_client = get_elasticsearch_client()
    es_ok = await es_client.ping()

    vector_store = get_vector_store()
    chroma_ok = vector_store.is_healthy()

    return HealthResponse(
        status="ok",
        version=settings.app_version,
        environment=settings.app_env,
        elasticsearch_reachable=es_ok,
        chromadb_reachable=chroma_ok,
    )


# =============================================================================
# Analysis
# =============================================================================

@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Analyse logs and metrics to identify root cause",
    tags=["Analysis"],
    responses={
        422: {"model": ErrorResponse, "description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
)
async def analyze(request: AnalysisRequest) -> AnalysisResponse:
    """
    **Main endpoint.**

    Accepts raw log text and optional metrics.  Runs the full RAG + LLM
    pipeline and returns a structured root-cause analysis.

    ### Minimal request
    ```json
    {
      "logs": "2024-05-01T13:22:01 ERROR [app] OutOfMemoryError: Java heap space"
    }
    ```

    ### Full request
    ```json
    {
      "logs": "...",
      "metrics": [{"name": "cpu_usage_percent", "value": 97.3, "timestamp": "..."}],
      "service": "payment-service",
      "time_window_minutes": 30,
      "use_mock_es": false
    }
    ```
    """
    try:
        service = get_analyzer_service()
        response = await service.run_analysis(request)
        return response
    except Exception as exc:
        logger.error("analysis_endpoint_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Analysis failed", "detail": str(exc)},
        )


# =============================================================================
# Demo / helper: analyse a mock scenario
# =============================================================================

@router.post(
    "/analyze/demo",
    response_model=AnalysisResponse,
    summary="Run analysis on a built-in failure scenario (no real logs needed)",
    tags=["Analysis"],
)
async def analyze_demo(
    scenario: Optional[str] = Query(
        default=None,
        description="Scenario name.  See GET /scenarios for options.",
    )
) -> AnalysisResponse:
    """
    Convenience endpoint for demos.  Generates mock logs and metrics for a
    named failure scenario and runs the full analysis pipeline.
    """
    try:
        mock_logs = generate_mock_logs(scenario=scenario)
        mock_metrics = generate_mock_metrics(scenario=scenario)

        request = AnalysisRequest(
            logs=mock_logs,
            metrics=mock_metrics,
            service=scenario or "demo-service",
            use_mock_es=False,
        )

        service = get_analyzer_service()
        return await service.run_analysis(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error("demo_analysis_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


# =============================================================================
# Scenarios
# =============================================================================

@router.get(
    "/scenarios",
    summary="List available mock failure scenarios",
    tags=["System"],
)
async def get_scenarios() -> dict:
    """Return the built-in failure scenarios available for demo analysis."""
    return {"scenarios": list_scenarios()}


# =============================================================================
# Incidents
# =============================================================================

@router.get(
    "/incidents",
    response_model=IncidentListResponse,
    summary="List all stored past incidents",
    tags=["Incidents"],
)
async def list_incidents() -> IncidentListResponse:
    """Return all incidents currently stored in the vector knowledge base."""
    svc = get_incident_service()
    return svc.list_incidents()


@router.post(
    "/incidents",
    response_model=dict,
    status_code=status.HTTP_201_CREATED,
    summary="Add a past incident to the knowledge base",
    tags=["Incidents"],
)
async def add_incident(incident: PastIncident = Body(...)) -> dict:
    """
    Embed and persist a past incident.

    The incident is converted to an embedding and stored in ChromaDB so that
    it can be retrieved during future analyses via semantic similarity search.
    """
    svc = get_incident_service()
    success = svc.add_incident(incident)

    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store incident – check logs for details",
        )

    return {"status": "created", "id": incident.id, "title": incident.title}


@router.delete(
    "/incidents",
    summary="Clear all incidents from the knowledge base",
    tags=["Incidents"],
    include_in_schema=not get_settings().is_production,  # hidden in prod
)
async def clear_incidents() -> dict:
    """
    **Dangerous**: Deletes ALL incidents from ChromaDB.
    Only available in non-production environments.
    """
    if settings.is_production:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not allowed in production",
        )

    svc = get_incident_service()
    svc.clear_all()
    return {"status": "cleared"}