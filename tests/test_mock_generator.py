"""
tests/test_mock_generator.py
-----------------------------
Tests for the mock log generator.
"""

from __future__ import annotations

import pytest

from app.ingestion.mock_log_generator import (
    generate_mock_logs,
    generate_mock_metrics,
    list_scenarios,
)
from app.models.schemas import MetricPoint


class TestMockLogGenerator:

    def test_returns_string(self):
        logs = generate_mock_logs()
        assert isinstance(logs, str)
        assert len(logs) > 0

    def test_all_scenarios_generate_logs(self):
        for scenario in list_scenarios():
            logs = generate_mock_logs(scenario=scenario)
            assert len(logs) > 0, f"No logs for scenario: {scenario}"

    def test_oom_kill_contains_error(self):
        logs = generate_mock_logs(scenario="oom_kill")
        assert "OutOfMemoryError" in logs or "OOM" in logs or "ERROR" in logs

    def test_db_pool_contains_error(self):
        logs = generate_mock_logs(scenario="db_connection_pool")
        assert "ERROR" in logs or "CRITICAL" in logs

    def test_unknown_scenario_raises(self):
        with pytest.raises(ValueError):
            generate_mock_logs(scenario="nonexistent_scenario")

    def test_none_scenario_picks_random(self):
        # Should not raise
        logs = generate_mock_logs(scenario=None)
        assert isinstance(logs, str)
        assert len(logs) > 0

    def test_background_lines_added(self):
        logs = generate_mock_logs(scenario="oom_kill", num_background_lines=5)
        lines = [l for l in logs.splitlines() if l.strip()]
        # Should have at least 5 background + scenario lines
        assert len(lines) >= 5

    def test_log_contains_newlines(self):
        logs = generate_mock_logs()
        assert "\n" in logs


class TestMockMetricGenerator:

    def test_returns_list(self):
        metrics = generate_mock_metrics()
        assert isinstance(metrics, list)

    def test_returns_metric_points(self):
        metrics = generate_mock_metrics()
        for m in metrics:
            assert isinstance(m, MetricPoint)

    def test_oom_metrics_include_heap(self):
        metrics = generate_mock_metrics(scenario="oom_kill")
        names = [m.name for m in metrics]
        assert "jvm_heap_used_percent" in names

    def test_cpu_metrics_include_cpu(self):
        metrics = generate_mock_metrics(scenario="cpu_spike")
        names = [m.name for m in metrics]
        assert "cpu_usage_percent" in names

    def test_generic_metrics_for_unknown_scenario(self):
        metrics = generate_mock_metrics(scenario="nonexistent")
        assert len(metrics) > 0
        names = [m.name for m in metrics]
        assert "cpu_usage_percent" in names

    def test_none_scenario_returns_generic(self):
        metrics = generate_mock_metrics(scenario=None)
        assert len(metrics) > 0


class TestListScenarios:

    def test_returns_dict(self):
        result = list_scenarios()
        assert isinstance(result, dict)

    def test_has_known_scenarios(self):
        result = list_scenarios()
        assert "oom_kill" in result
        assert "db_connection_pool" in result
        assert "disk_full" in result
        assert "cpu_spike" in result
        assert "network_partition" in result

    def test_all_values_are_strings(self):
        result = list_scenarios()
        for key, val in result.items():
            assert isinstance(key, str)
            assert isinstance(val, str)