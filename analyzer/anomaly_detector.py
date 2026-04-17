"""
analyzer/anomaly_detector.py
-----------------------------
Statistical and threshold-based anomaly detection on time-series metrics.

Two complementary approaches are combined:
  1. Threshold-based: compare the latest metric value against a hard threshold.
  2. Z-score based:   detect statistical outliers across a metric series.

Both approaches use only numpy / standard-library, so there are no ML model
dependencies for this module.
"""

from __future__ import annotations

import statistics
from typing import Optional

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import AnomalyResult, MetricPoint, Severity

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Thresholds (can be overridden via Settings)
# ---------------------------------------------------------------------------

_DEFAULT_THRESHOLDS: dict[str, float] = {
    "cpu_usage_percent": 90.0,
    "memory_used_percent": 85.0,
    "jvm_heap_used_percent": 85.0,
    "error_rate_percent": 5.0,
    "db_pool_used_percent": 90.0,
    "disk_used_percent": 90.0,
    "gc_pause_ms": 3000.0,
    "db_query_latency_ms": 5000.0,
    "http_5xx_rate": 10.0,
    "kafka_consumer_lag": 50000.0,
}


def _get_threshold(metric_name: str) -> Optional[float]:
    """Return the configured threshold for *metric_name*, or None."""
    settings = get_settings()

    # Override with settings values where available
    override_map = {
        "cpu_usage_percent": settings.anomaly_cpu_threshold,
        "memory_used_percent": settings.anomaly_memory_threshold,
        "error_rate_percent": settings.anomaly_error_rate_threshold,
    }
    if metric_name in override_map:
        return override_map[metric_name]

    return _DEFAULT_THRESHOLDS.get(metric_name)


def _severity_from_excess(excess_pct: float) -> Severity:
    """Map how far a value exceeds its threshold → severity level."""
    if excess_pct >= 30:
        return Severity.CRITICAL
    if excess_pct >= 15:
        return Severity.HIGH
    if excess_pct >= 5:
        return Severity.MEDIUM
    return Severity.LOW


def _severity_from_zscore(zscore: float) -> Severity:
    abs_z = abs(zscore)
    if abs_z >= 5:
        return Severity.CRITICAL
    if abs_z >= 4:
        return Severity.HIGH
    if abs_z >= 3:
        return Severity.MEDIUM
    return Severity.LOW


# ---------------------------------------------------------------------------
# Core detection functions
# ---------------------------------------------------------------------------

def detect_threshold_anomalies(metrics: list[MetricPoint]) -> list[AnomalyResult]:
    """
    Compare the latest value of each metric series against its threshold.

    Groups *metrics* by name, takes the latest value per group, and checks
    against _DEFAULT_THRESHOLDS (overridden by Settings where applicable).
    """
    if not metrics:
        return []

    # Group by metric name → latest point
    latest: dict[str, MetricPoint] = {}
    for pt in metrics:
        if pt.name not in latest or pt.timestamp > latest[pt.name].timestamp:
            latest[pt.name] = pt

    results: list[AnomalyResult] = []

    for name, point in latest.items():
        threshold = _get_threshold(name)
        if threshold is None:
            continue  # no threshold configured for this metric

        is_anomalous = point.value > threshold
        excess_pct = ((point.value - threshold) / threshold * 100) if is_anomalous else 0.0
        severity = _severity_from_excess(excess_pct) if is_anomalous else Severity.LOW

        if is_anomalous:
            logger.info(
                "threshold_anomaly_detected",
                metric=name,
                value=point.value,
                threshold=threshold,
                excess_pct=round(excess_pct, 1),
            )

        results.append(
            AnomalyResult(
                metric_name=name,
                current_value=round(point.value, 2),
                threshold=threshold,
                is_anomalous=is_anomalous,
                severity=severity,
                description=(
                    f"{name} = {point.value:.1f} exceeds threshold {threshold:.1f} "
                    f"by {excess_pct:.1f}%"
                    if is_anomalous
                    else f"{name} = {point.value:.1f} is within normal range "
                    f"(threshold {threshold:.1f})"
                ),
            )
        )

    return results


def detect_zscore_anomalies(
    metrics: list[MetricPoint],
    zscore_threshold: Optional[float] = None,
) -> list[AnomalyResult]:
    """
    Detect statistical outliers within each metric's time series using Z-score.

    Only the LAST point of each series is evaluated (we want to know if the
    current state is anomalous relative to its recent history).

    Args:
        metrics:           List of metric data points (mix of series OK).
        zscore_threshold:  Absolute Z-score above which a point is anomalous.
                           Defaults to settings.anomaly_zscore_threshold.
    """
    if not metrics:
        return []

    settings = get_settings()
    threshold = zscore_threshold or settings.anomaly_zscore_threshold

    # Group points by metric name
    series: dict[str, list[MetricPoint]] = {}
    for pt in metrics:
        series.setdefault(pt.name, []).append(pt)

    results: list[AnomalyResult] = []

    for name, points in series.items():
        if len(points) < 4:
            # Not enough history for a meaningful Z-score
            continue

        points_sorted = sorted(points, key=lambda p: p.timestamp)
        values = np.array([p.value for p in points_sorted], dtype=float)

        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))

        if std < 1e-9:
            # No variance – cannot compute Z-score
            continue

        latest_val = values[-1]
        zscore = (latest_val - mean) / std
        is_anomalous = abs(zscore) > threshold

        if is_anomalous:
            severity = _severity_from_zscore(zscore)
            direction = "above" if zscore > 0 else "below"
            description = (
                f"{name} z-score={zscore:.2f} – latest value {latest_val:.2f} "
                f"is {direction} the series mean ({mean:.2f} ± {std:.2f})"
            )
            logger.info(
                "zscore_anomaly_detected",
                metric=name,
                zscore=round(zscore, 2),
                latest=latest_val,
                mean=round(mean, 2),
                std=round(std, 2),
            )

            # Use the configured threshold as a reference
            config_threshold = _get_threshold(name) or mean + threshold * std

            results.append(
                AnomalyResult(
                    metric_name=name,
                    current_value=round(latest_val, 2),
                    threshold=round(config_threshold, 2),
                    zscore=round(zscore, 3),
                    is_anomalous=True,
                    severity=severity,
                    description=description,
                )
            )

    return results


# ---------------------------------------------------------------------------
# Combined entry-point
# ---------------------------------------------------------------------------

def detect_all_anomalies(metrics: list[MetricPoint]) -> list[AnomalyResult]:
    """
    Run both threshold-based and Z-score anomaly detection, merge results,
    and deduplicate (prefer threshold result when both fire for the same metric).

    Returns only anomalous results, sorted by severity descending.
    """
    threshold_results = detect_threshold_anomalies(metrics)
    zscore_results = detect_zscore_anomalies(metrics)

    # Deduplicate: if threshold already flagged a metric, skip zscore duplicate
    threshold_names = {r.metric_name for r in threshold_results if r.is_anomalous}
    merged = threshold_results + [
        r for r in zscore_results if r.metric_name not in threshold_names
    ]

    # Keep only anomalous, sort by severity
    severity_order = {
        Severity.CRITICAL: 4,
        Severity.HIGH: 3,
        Severity.MEDIUM: 2,
        Severity.LOW: 1,
    }
    anomalous = [r for r in merged if r.is_anomalous]
    anomalous.sort(key=lambda r: severity_order.get(r.severity, 0), reverse=True)

    logger.info(
        "anomaly_detection_complete",
        total_metrics=len({m.name for m in metrics}),
        anomalies_found=len(anomalous),
    )
    return anomalous


def format_anomalies_for_prompt(anomalies: list[AnomalyResult]) -> str:
    """
    Render anomaly results as a compact text block for inclusion in an LLM prompt.
    """
    if not anomalies:
        return "No metric anomalies detected."

    lines = [f"Detected {len(anomalies)} metric anomalie(s):"]
    for a in anomalies:
        lines.append(
            f"  [{a.severity}] {a.metric_name}: {a.description}"
        )
    return "\n".join(lines)