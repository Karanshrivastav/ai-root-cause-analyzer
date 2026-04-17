"""
app/models/schemas.py
---------------------
Pydantic models (request / response schemas) for the entire application.
These are the single source of truth for data shapes across API, services,
and the RAG pipeline.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


# =============================================================================
# Enumerations
# =============================================================================

class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ConfidenceLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
    EXCEPTION = "EXCEPTION"


# =============================================================================
# Log / Metrics Models
# =============================================================================

class LogEntry(BaseModel):
    """Represents a single parsed log line."""
    timestamp: datetime
    level: LogLevel
    message: str
    service: Optional[str] = None
    host: Optional[str] = None
    trace_id: Optional[str] = None
    raw: Optional[str] = None  # original unprocessed line

    class Config:
        use_enum_values = True


class MetricPoint(BaseModel):
    """A single time-series metric data point."""
    name: str = Field(..., description="Metric name, e.g. cpu_usage_percent")
    value: float
    timestamp: datetime
    labels: dict[str, str] = Field(default_factory=dict)
    unit: Optional[str] = None


class AnomalyResult(BaseModel):
    """Result of anomaly detection on a metric series."""
    metric_name: str
    current_value: float
    threshold: float
    zscore: Optional[float] = None
    is_anomalous: bool
    severity: Severity
    description: str


# =============================================================================
# Past Incident (used in RAG)
# =============================================================================

class PastIncident(BaseModel):
    """A historical incident stored in the vector database."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str
    root_cause: str
    fix_applied: str
    service: Optional[str] = None
    severity: Severity = Severity.MEDIUM
    tags: list[str] = Field(default_factory=list)
    occurred_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    # Computed embedding is NOT stored here; ChromaDB manages it


class SimilarIncident(BaseModel):
    """A retrieved similar incident with a similarity score."""
    incident: PastIncident
    similarity_score: float = Field(..., ge=0.0, le=1.0)


# =============================================================================
# Analysis Request / Response
# =============================================================================

class AnalysisRequest(BaseModel):
    """
    POST /analyze request body.
    Caller may supply raw log text and/or metrics, plus an optional service tag.
    """
    logs: str = Field(
        ...,
        description="Raw log text to analyze (newline-separated)",
        min_length=10,
    )
    metrics: list[MetricPoint] = Field(
        default_factory=list,
        description="Optional list of recent metric data points",
    )
    service: Optional[str] = Field(
        default=None,
        description="Service / application name for context",
    )
    time_window_minutes: int = Field(
        default=60,
        ge=1,
        le=1440,
        description="Look-back window used to fetch logs (informational)",
    )
    use_mock_es: bool = Field(
        default=False,
        description="If true, supplement with mock Elasticsearch logs",
    )

    @field_validator("logs")
    @classmethod
    def strip_logs(cls, v: str) -> str:
        return v.strip()


class RootCauseAnalysis(BaseModel):
    """
    Structured LLM output.  The LLM is instructed to return this exact shape.
    """
    root_cause: str = Field(..., description="Identified root cause of the failure")
    confidence: ConfidenceLevel = Field(..., description="LLM confidence in the diagnosis")
    evidence: str = Field(..., description="Supporting log / metric evidence")
    suggested_fixes: list[str] = Field(
        ...,
        description="Ordered list of suggested remediation steps",
        min_length=1,
    )

    class Config:
        use_enum_values = True


class AnalysisResponse(BaseModel):
    """
    POST /analyze full response envelope.
    """
    analysis_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    service: Optional[str] = None
    filtered_log_lines: int = Field(..., description="Number of log lines passed to LLM")
    anomalies_detected: list[AnomalyResult] = Field(default_factory=list)
    similar_incidents: list[SimilarIncident] = Field(default_factory=list)
    analysis: RootCauseAnalysis
    processing_time_ms: Optional[float] = None
    model_used: Optional[str] = None


# =============================================================================
# API Utility Models
# =============================================================================

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    environment: str
    elasticsearch_reachable: bool
    chromadb_reachable: bool
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class IncidentListResponse(BaseModel):
    total: int
    incidents: list[PastIncident]


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[Any] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)