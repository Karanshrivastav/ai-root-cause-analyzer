"""
app/services/analyzer_service.py
---------------------------------
Orchestrates the complete analysis pipeline:

  1. Ingest: fetch logs from Elasticsearch (or use provided raw text).
  2. Process: filter, deduplicate, and mask PII in logs.
  3. Detect: run anomaly detection on provided metrics.
  4. Retrieve: query the vector store for similar past incidents.
  5. Analyse: call the LLM engine with all gathered context.
  6. Return: structured AnalysisResponse.
"""

from __future__ import annotations

import time
from typing import Optional

from analyzer.anomaly_detector import detect_all_anomalies
from analyzer.llm_engine import get_llm_engine
from app.core.config import get_settings
from app.core.logging import get_logger
from app.ingestion.elasticsearch_client import get_elasticsearch_client
from app.ingestion.mock_log_generator import generate_mock_logs, generate_mock_metrics
from app.models.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    MetricPoint,
)
from app.utils.log_processor import process_logs
from rag.retriever import get_retriever

logger = get_logger(__name__)


class AnalyzerService:
    """
    Stateless service class that drives a single root-cause analysis run.
    All heavy dependencies (LLM, vector store, ES) are injected lazily.
    """

    def __init__(self) -> None:
        self._settings = get_settings()

    async def run_analysis(self, request: AnalysisRequest) -> AnalysisResponse:
        """
        Execute the full pipeline for the given AnalysisRequest.

        Args:
            request: Validated API request body.

        Returns:
            AnalysisResponse containing the root-cause analysis.
        """
        start = time.perf_counter()
        logger.info(
            "analysis_started",
            service=request.service,
            log_len=len(request.logs),
            metrics_count=len(request.metrics),
        )

        # ── Step 1: Aggregate logs ────────────────────────────────────────
        raw_logs = request.logs

        if request.use_mock_es:
            # Supplement with mock ES logs for demo / testing
            mock_logs = generate_mock_logs(num_background_lines=10)
            raw_logs = raw_logs + "\n" + mock_logs
            logger.debug("mock_logs_appended")
        else:
            # Try to fetch additional logs from Elasticsearch
            es_client = get_elasticsearch_client()
            if await es_client.ping():
                es_lines = await es_client.fetch_logs(
                    service=request.service,
                    lookback_minutes=request.time_window_minutes,
                    levels=["ERROR", "CRITICAL"],
                )
                if es_lines:
                    raw_logs = raw_logs + "\n" + "\n".join(es_lines)
                    logger.info("es_logs_appended", count=len(es_lines))

        # ── Step 2: Process logs ─────────────────────────────────────────
        filtered_entries, log_summary = process_logs(
            raw_logs, max_lines=self._settings.log_max_lines
        )

        # ── Step 3: Anomaly detection ────────────────────────────────────
        metrics: list[MetricPoint] = request.metrics

        if not metrics and request.use_mock_es:
            # Generate synthetic metrics for demo purposes
            metrics = generate_mock_metrics()

        anomalies = detect_all_anomalies(metrics)

        # ── Step 4: RAG – retrieve similar incidents ──────────────────────
        retriever = get_retriever()
        # Use log summary as the RAG query (rich enough for semantic matching)
        rag_query = _build_rag_query(log_summary, anomalies, request.service)
        similar_incidents = await retriever.aretrieve(rag_query)

        # ── Step 5: LLM analysis ─────────────────────────────────────────
        engine = get_llm_engine()
        time_window = f"last {request.time_window_minutes} minutes"

        analysis = await engine.analyse(
            log_summary=log_summary,
            anomalies=anomalies,
            similar_incidents=similar_incidents,
            service=request.service,
            time_window=time_window,
            log_line_count=len(filtered_entries),
        )

        # ── Step 6: Build response ────────────────────────────────────────
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

        response = AnalysisResponse(
            service=request.service,
            filtered_log_lines=len(filtered_entries),
            anomalies_detected=anomalies,
            similar_incidents=similar_incidents,
            analysis=analysis,
            processing_time_ms=elapsed_ms,
            model_used=engine.model_name,
        )

        logger.info(
            "analysis_complete",
            service=request.service,
            filtered_lines=len(filtered_entries),
            anomalies=len(anomalies),
            similar_incidents=len(similar_incidents),
            confidence=analysis.confidence,
            elapsed_ms=elapsed_ms,
        )

        return response


def _build_rag_query(
    log_summary: str,
    anomalies,
    service: Optional[str],
) -> str:
    """
    Construct a concise query string for the RAG retrieval step.
    Combines the first ~500 chars of the log summary with anomaly names.
    """
    parts = []
    if service:
        parts.append(f"service:{service}")
    parts.append(log_summary[:500])
    if anomalies:
        metric_names = [a.metric_name for a in anomalies[:3]]
        parts.append("anomalies: " + ", ".join(metric_names))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_analyzer_service: Optional[AnalyzerService] = None


def get_analyzer_service() -> AnalyzerService:
    """Return the application-wide AnalyzerService singleton."""
    global _analyzer_service
    if _analyzer_service is None:
        _analyzer_service = AnalyzerService()
    return _analyzer_service