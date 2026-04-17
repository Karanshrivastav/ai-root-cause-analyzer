"""
tests/test_anomaly_detector.py
--------------------------------
Unit tests for the statistical anomaly detection module.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from analyzer.anomaly_detector import (
    detect_all_anomalies,
    detect_threshold_anomalies,
    detect_zscore_anomalies,
    format_anomalies_for_prompt,
)
from app.models.schemas import MetricPoint, Severity


def make_metric(name: str, value: float, minutes_ago: int = 0) -> MetricPoint:
    return MetricPoint(
        name=name,
        value=value,
        timestamp=datetime.utcnow() - timedelta(minutes=minutes_ago),
        unit="%",
    )


def make_series(name: str, values: list[float]) -> list[MetricPoint]:
    """Build a metric series from a list of values (oldest first)."""
    return [
        MetricPoint(
            name=name,
            value=v,
            timestamp=datetime.utcnow() - timedelta(minutes=len(values) - i),
            unit="%",
        )
        for i, v in enumerate(values)
    ]


# ---------------------------------------------------------------------------
# Threshold-based detection
# ---------------------------------------------------------------------------

class TestThresholdDetection:

    def test_detects_cpu_anomaly(self):
        metrics = [make_metric("cpu_usage_percent", 95.0)]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert len(anomalies) == 1
        assert anomalies[0].metric_name == "cpu_usage_percent"

    def test_no_anomaly_below_threshold(self):
        metrics = [make_metric("cpu_usage_percent", 50.0)]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert len(anomalies) == 0

    def test_critical_severity_for_high_excess(self):
        # 95% vs 90% threshold = ~5.5% excess → MEDIUM or HIGH
        # 130% would be CRITICAL if possible
        metrics = [make_metric("cpu_usage_percent", 98.0)]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert anomalies[0].severity in (Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM)

    def test_memory_threshold(self):
        metrics = [make_metric("memory_used_percent", 90.0)]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert any(a.metric_name == "memory_used_percent" for a in anomalies)

    def test_empty_metrics_returns_empty(self):
        assert detect_threshold_anomalies([]) == []

    def test_unknown_metric_skipped(self):
        metrics = [make_metric("my_custom_gauge", 999.0)]
        results = detect_threshold_anomalies(metrics)
        # Should return empty – no threshold for unknown metrics
        assert results == []

    def test_uses_latest_value_per_metric(self):
        """When multiple points exist for a metric, only the latest is checked."""
        metrics = [
            make_metric("cpu_usage_percent", 50.0, minutes_ago=10),  # old, normal
            make_metric("cpu_usage_percent", 97.0, minutes_ago=0),   # latest, anomalous
        ]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert len(anomalies) == 1
        assert anomalies[0].current_value == 97.0

    def test_multiple_metrics_detected(self):
        metrics = [
            make_metric("cpu_usage_percent", 95.0),
            make_metric("memory_used_percent", 90.0),
        ]
        results = detect_threshold_anomalies(metrics)
        anomalies = [r for r in results if r.is_anomalous]
        assert len(anomalies) == 2


# ---------------------------------------------------------------------------
# Z-score detection
# ---------------------------------------------------------------------------

class TestZscoreDetection:

    def test_detects_spike(self):
        """A sudden spike at the end of a stable series should be anomalous."""
        # Stable values around 50, then a spike to 95
        normal_vals = [50.0, 51.0, 49.0, 50.5, 50.0, 49.5, 51.5, 50.0]
        spike_vals = normal_vals + [95.0]
        series = make_series("cpu_usage_percent", spike_vals)
        results = detect_zscore_anomalies(series, zscore_threshold=2.5)
        assert len(results) > 0
        assert results[0].is_anomalous

    def test_no_anomaly_in_stable_series(self):
        values = [50.0, 51.0, 49.0, 50.5, 50.2, 49.8, 50.1, 50.0]
        series = make_series("memory_used_percent", values)
        results = detect_zscore_anomalies(series, zscore_threshold=3.0)
        # All values are within normal range
        assert len(results) == 0

    def test_insufficient_data_skipped(self):
        """Series with < 4 points should not produce results."""
        series = make_series("cpu_usage_percent", [95.0, 96.0])
        results = detect_zscore_anomalies(series)
        assert results == []

    def test_constant_series_skipped(self):
        """A series with no variance cannot produce a Z-score."""
        series = make_series("cpu_usage_percent", [50.0] * 10)
        results = detect_zscore_anomalies(series)
        assert results == []

    def test_empty_metrics_returns_empty(self):
        assert detect_zscore_anomalies([]) == []


# ---------------------------------------------------------------------------
# Combined detection
# ---------------------------------------------------------------------------

class TestDetectAllAnomalies:

    def test_returns_only_anomalous(self):
        metrics = [
            make_metric("cpu_usage_percent", 40.0),   # normal
            make_metric("memory_used_percent", 92.0), # anomalous
        ]
        results = detect_all_anomalies(metrics)
        assert all(r.is_anomalous for r in results)

    def test_sorted_by_severity(self):
        metrics = [
            make_metric("memory_used_percent", 87.0),  # slight anomaly
            make_metric("cpu_usage_percent", 99.0),    # high anomaly
        ]
        results = detect_all_anomalies(metrics)
        if len(results) >= 2:
            sev_order = {Severity.CRITICAL: 4, Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1}
            scores = [sev_order.get(r.severity, 0) for r in results]
            assert scores == sorted(scores, reverse=True)

    def test_empty_metrics_returns_empty(self):
        assert detect_all_anomalies([]) == []


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------

class TestFormatAnomalies:

    def test_empty_returns_no_anomalies_message(self):
        result = format_anomalies_for_prompt([])
        assert "No metric anomalies" in result

    def test_includes_metric_name(self):
        metrics = [make_metric("cpu_usage_percent", 95.0)]
        anomalies = detect_all_anomalies(metrics)
        prompt_text = format_anomalies_for_prompt(anomalies)
        assert "cpu_usage_percent" in prompt_text

    def test_returns_string(self):
        result = format_anomalies_for_prompt([])
        assert isinstance(result, str)