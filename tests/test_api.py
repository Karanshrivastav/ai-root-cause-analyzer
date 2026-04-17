"""
tests/test_api.py
------------------
Integration tests for the FastAPI endpoints.
LLM and vector store are fully mocked so tests run without API keys.
"""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models.schemas import (
    AnalysisResponse,
    AnomalyResult,
    ConfidenceLevel,
    RootCauseAnalysis,
    Severity,
    SimilarIncident,
    PastIncident,
    HealthResponse,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """Create a test client for the FastAPI app."""
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def make_mock_analysis() -> RootCauseAnalysis:
    return RootCauseAnalysis(
        root_cause="Database connection pool exhausted due to slow queries",
        confidence=ConfidenceLevel.HIGH,
        evidence="Log lines show HikariPool timeout errors. DB pool at 100% for 3 minutes.",
        suggested_fixes=[
            "Add index on orders.user_id column",
            "Increase connection pool size to 100",
            "Set query timeout to 10s",
        ],
    )


def make_mock_response() -> AnalysisResponse:
    return AnalysisResponse(
        analysis_id="test-analysis-001",
        timestamp=datetime.utcnow(),
        service="test-service",
        filtered_log_lines=5,
        anomalies_detected=[
            AnomalyResult(
                metric_name="cpu_usage_percent",
                current_value=95.0,
                threshold=90.0,
                is_anomalous=True,
                severity=Severity.HIGH,
                description="CPU at 95% exceeds threshold of 90%",
            )
        ],
        similar_incidents=[],
        analysis=make_mock_analysis(),
        processing_time_ms=123.4,
        model_used="gpt-4o",
    )


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        with patch(
            "app.api.routes.get_elasticsearch_client"
        ) as mock_es, patch(
            "app.api.routes.get_vector_store"
        ) as mock_vs:
            mock_es.return_value.ping = AsyncMock(return_value=False)
            mock_vs.return_value.is_healthy = MagicMock(return_value=True)

            resp = client.get("/api/v1/health")
            assert resp.status_code == 200

    def test_health_response_structure(self, client):
        with patch(
            "app.api.routes.get_elasticsearch_client"
        ) as mock_es, patch(
            "app.api.routes.get_vector_store"
        ) as mock_vs:
            mock_es.return_value.ping = AsyncMock(return_value=False)
            mock_vs.return_value.is_healthy = MagicMock(return_value=True)

            resp = client.get("/api/v1/health")
            data = resp.json()
            assert "status" in data
            assert "version" in data
            assert "environment" in data
            assert "elasticsearch_reachable" in data
            assert "chromadb_reachable" in data

    def test_health_status_ok(self, client):
        with patch(
            "app.api.routes.get_elasticsearch_client"
        ) as mock_es, patch(
            "app.api.routes.get_vector_store"
        ) as mock_vs:
            mock_es.return_value.ping = AsyncMock(return_value=False)
            mock_vs.return_value.is_healthy = MagicMock(return_value=True)

            resp = client.get("/api/v1/health")
            assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Analyze endpoint
# ---------------------------------------------------------------------------

class TestAnalyzeEndpoint:

    SAMPLE_PAYLOAD = {
        "logs": (
            "2024-05-01T10:00:00 ERROR [payment] DB connection timeout\n"
            "2024-05-01T10:00:01 CRITICAL [payment] Max retries exceeded\n"
            "2024-05-01T10:00:02 EXCEPTION [payment] java.lang.RuntimeException"
        ),
        "service": "payment-service",
        "time_window_minutes": 30,
    }

    def test_analyze_returns_200(self, client):
        with patch(
            "app.services.analyzer_service.get_analyzer_service"
        ) as mock_svc:
            mock_svc.return_value.run_analysis = AsyncMock(
                return_value=make_mock_response()
            )
            resp = client.post("/api/v1/analyze", json=self.SAMPLE_PAYLOAD)
            assert resp.status_code == 200

    def test_analyze_response_has_required_fields(self, client):
        with patch(
            "app.services.analyzer_service.get_analyzer_service"
        ) as mock_svc:
            mock_svc.return_value.run_analysis = AsyncMock(
                return_value=make_mock_response()
            )
            resp = client.post("/api/v1/analyze", json=self.SAMPLE_PAYLOAD)
            data = resp.json()
            assert "analysis_id" in data
            assert "analysis" in data
            assert "root_cause" in data["analysis"]
            assert "confidence" in data["analysis"]
            assert "evidence" in data["analysis"]
            assert "suggested_fixes" in data["analysis"]

    def test_analyze_returns_list_of_fixes(self, client):
        with patch(
            "app.services.analyzer_service.get_analyzer_service"
        ) as mock_svc:
            mock_svc.return_value.run_analysis = AsyncMock(
                return_value=make_mock_response()
            )
            resp = client.post("/api/v1/analyze", json=self.SAMPLE_PAYLOAD)
            fixes = resp.json()["analysis"]["suggested_fixes"]
            assert isinstance(fixes, list)
            assert len(fixes) >= 1

    def test_analyze_rejects_empty_logs(self, client):
        payload = {"logs": "   "}
        resp = client.post("/api/v1/analyze", json=payload)
        assert resp.status_code == 422

    def test_analyze_rejects_missing_logs(self, client):
        resp = client.post("/api/v1/analyze", json={"service": "test"})
        assert resp.status_code == 422

    def test_analyze_rejects_too_short_logs(self, client):
        resp = client.post("/api/v1/analyze", json={"logs": "short"})
        assert resp.status_code == 422

    def test_analyze_with_metrics(self, client):
        payload = {
            **self.SAMPLE_PAYLOAD,
            "metrics": [
                {
                    "name": "cpu_usage_percent",
                    "value": 95.0,
                    "timestamp": "2024-05-01T10:00:00",
                }
            ],
        }
        with patch(
            "app.services.analyzer_service.get_analyzer_service"
        ) as mock_svc:
            mock_svc.return_value.run_analysis = AsyncMock(
                return_value=make_mock_response()
            )
            resp = client.post("/api/v1/analyze", json=payload)
            assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Incidents endpoint
# ---------------------------------------------------------------------------

class TestIncidentsEndpoint:

    def test_list_incidents_returns_200(self, client):
        with patch(
            "app.api.routes.get_incident_service"
        ) as mock_svc:
            from app.models.schemas import IncidentListResponse
            mock_svc.return_value.list_incidents = MagicMock(
                return_value=IncidentListResponse(total=0, incidents=[])
            )
            resp = client.get("/api/v1/incidents")
            assert resp.status_code == 200

    def test_list_incidents_structure(self, client):
        with patch(
            "app.api.routes.get_incident_service"
        ) as mock_svc:
            from app.models.schemas import IncidentListResponse
            mock_svc.return_value.list_incidents = MagicMock(
                return_value=IncidentListResponse(total=0, incidents=[])
            )
            resp = client.get("/api/v1/incidents")
            data = resp.json()
            assert "total" in data
            assert "incidents" in data
            assert isinstance(data["incidents"], list)

    def test_add_incident_returns_201(self, client):
        incident_payload = {
            "title": "Test DB Connection Failure",
            "description": "Database connections exhausted during peak load",
            "root_cause": "Missing database index caused slow queries",
            "fix_applied": "Added index and increased pool size",
            "service": "api-service",
            "severity": "HIGH",
            "tags": ["database", "connection-pool"],
        }
        with patch(
            "app.api.routes.get_incident_service"
        ) as mock_svc:
            mock_svc.return_value.add_incident = MagicMock(return_value=True)
            resp = client.post("/api/v1/incidents", json=incident_payload)
            assert resp.status_code == 201

    def test_add_incident_response_has_id(self, client):
        incident_payload = {
            "title": "Test Incident",
            "description": "Test description for incident",
            "root_cause": "Root cause of the test incident",
            "fix_applied": "Fix was applied to the system",
        }
        with patch(
            "app.api.routes.get_incident_service"
        ) as mock_svc:
            mock_svc.return_value.add_incident = MagicMock(return_value=True)
            resp = client.post("/api/v1/incidents", json=incident_payload)
            assert "id" in resp.json()


# ---------------------------------------------------------------------------
# Scenarios endpoint
# ---------------------------------------------------------------------------

class TestScenariosEndpoint:

    def test_scenarios_returns_200(self, client):
        resp = client.get("/api/v1/scenarios")
        assert resp.status_code == 200

    def test_scenarios_returns_dict(self, client):
        resp = client.get("/api/v1/scenarios")
        data = resp.json()
        assert "scenarios" in data
        assert isinstance(data["scenarios"], dict)
        assert len(data["scenarios"]) > 0

    def test_known_scenario_present(self, client):
        resp = client.get("/api/v1/scenarios")
        scenarios = resp.json()["scenarios"]
        assert "oom_kill" in scenarios