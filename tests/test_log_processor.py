"""
tests/test_log_processor.py
----------------------------
Unit tests for the log processing pipeline.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from app.utils.log_processor import (
    deduplicate_lines,
    filter_relevant_lines,
    parse_log_lines,
    process_logs,
    summarise_log_block,
    truncate_to_limit,
)
from app.models.schemas import LogLevel

# ---------------------------------------------------------------------------
# Sample log fixtures
# ---------------------------------------------------------------------------

SAMPLE_LOGS = """\
2024-05-01T10:00:00 INFO  [app] Application started
2024-05-01T10:01:00 INFO  [app] HTTP 200 GET /api/health 4ms
2024-05-01T10:02:00 WARNING [app] High memory usage: 82%
2024-05-01T10:03:00 ERROR [payment] Database connection timeout after 5000ms
2024-05-01T10:03:01 ERROR [payment] Retrying connection (1/3)
2024-05-01T10:03:02 CRITICAL [payment] Max retries exceeded – service unavailable
2024-05-01T10:03:03 EXCEPTION [payment] java.lang.RuntimeException: Cannot connect to DB
2024-05-01T10:03:04   at com.acme.DB.connect(DB.java:42)
2024-05-01T10:04:00 INFO  [app] HTTP 503 POST /api/pay 12ms
"""

DUPLICATE_LOGS = """\
2024-05-01T10:00:00 ERROR [app] Connection refused: db:5432
2024-05-01T10:00:01 ERROR [app] Connection refused: db:5432
2024-05-01T10:00:02 ERROR [app] Connection refused: db:5432
2024-05-01T10:00:03 ERROR [app] Connection refused: db:5432
2024-05-01T10:00:04 ERROR [app] Connection refused: db:5432
"""

CLEAN_LOGS = """\
2024-05-01T10:00:00 INFO [app] All systems nominal
2024-05-01T10:01:00 INFO [app] Cache hit ratio 95%
2024-05-01T10:02:00 DEBUG [app] Processing batch 1001
"""

# ---------------------------------------------------------------------------
# Tests: parse_log_lines
# ---------------------------------------------------------------------------

class TestParseLogLines:

    def test_returns_log_entries(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        assert len(entries) > 0

    def test_detects_error_level(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        levels = [e.level.upper() for e in entries]
        assert "ERROR" in levels

    def test_detects_critical_level(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        levels = [e.level.upper() for e in entries]
        assert "CRITICAL" in levels

    def test_detects_exception_level(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        levels = [e.level.upper() for e in entries]
        assert "EXCEPTION" in levels

    def test_timestamps_parsed(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        for entry in entries:
            assert isinstance(entry.timestamp, datetime)

    def test_empty_input_returns_empty_list(self):
        assert parse_log_lines("") == []

    def test_whitespace_only_returns_empty_list(self):
        assert parse_log_lines("   \n\n  ") == []

    def test_pii_masking_applied(self):
        pii_log = "2024-05-01T10:00:00 ERROR [app] Failed for user john@example.com"
        entries = parse_log_lines(pii_log)
        assert len(entries) == 1
        assert "john@example.com" not in entries[0].message
        assert "[MASKED_EMAIL]" in entries[0].message


# ---------------------------------------------------------------------------
# Tests: filter_relevant_lines
# ---------------------------------------------------------------------------

class TestFilterRelevantLines:

    def test_keeps_error_lines(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        filtered = filter_relevant_lines(entries)
        levels = {e.level.upper() for e in filtered}
        assert "ERROR" in levels

    def test_keeps_critical_lines(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        filtered = filter_relevant_lines(entries)
        levels = {e.level.upper() for e in filtered}
        assert "CRITICAL" in levels

    def test_removes_info_lines(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        filtered = filter_relevant_lines(entries)
        # INFO should not appear unless it contains a traceback
        for e in filtered:
            assert e.level.upper() not in ("INFO", "DEBUG")

    def test_clean_logs_return_empty(self):
        entries = parse_log_lines(CLEAN_LOGS)
        filtered = filter_relevant_lines(entries)
        assert filtered == []

    def test_traceback_lines_kept(self):
        tb_log = "2024-05-01T10:00:00 INFO  Traceback (most recent call last):\n  File foo.py"
        entries = parse_log_lines(tb_log)
        filtered = filter_relevant_lines(entries)
        assert len(filtered) > 0


# ---------------------------------------------------------------------------
# Tests: deduplicate_lines
# ---------------------------------------------------------------------------

class TestDeduplicateLines:

    def test_removes_consecutive_duplicates(self):
        entries = parse_log_lines(DUPLICATE_LOGS)
        deduped = deduplicate_lines(entries)
        assert len(deduped) < len(entries)
        assert len(deduped) == 1  # all 5 lines are the same message

    def test_empty_list_returns_empty(self):
        assert deduplicate_lines([]) == []

    def test_unique_lines_unchanged(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        # Filter first to get relevant lines
        relevant = filter_relevant_lines(entries)
        deduped = deduplicate_lines(relevant)
        # All relevant lines in sample are unique, so nothing should be removed
        assert len(deduped) == len(relevant)


# ---------------------------------------------------------------------------
# Tests: truncate_to_limit
# ---------------------------------------------------------------------------

class TestTruncateToLimit:

    def test_truncates_to_limit(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        truncated = truncate_to_limit(entries, max_lines=3)
        assert len(truncated) == 3

    def test_keeps_tail(self):
        """Truncation should keep the MOST RECENT lines."""
        entries = parse_log_lines(SAMPLE_LOGS)
        truncated = truncate_to_limit(entries, max_lines=2)
        all_msgs = [e.message for e in entries[-2:]]
        trunc_msgs = [e.message for e in truncated]
        assert all_msgs == trunc_msgs

    def test_no_truncation_when_under_limit(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        count = len(entries)
        truncated = truncate_to_limit(entries, max_lines=count + 100)
        assert len(truncated) == count


# ---------------------------------------------------------------------------
# Tests: summarise_log_block
# ---------------------------------------------------------------------------

class TestSummariseLogBlock:

    def test_returns_string(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        summary = summarise_log_block(entries)
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_empty_entries_returns_placeholder(self):
        result = summarise_log_block([])
        assert "No relevant" in result

    def test_contains_level_counts(self):
        entries = parse_log_lines(SAMPLE_LOGS)
        filtered = filter_relevant_lines(entries)
        summary = summarise_log_block(filtered)
        assert "ERROR" in summary or "CRITICAL" in summary


# ---------------------------------------------------------------------------
# Tests: full pipeline
# ---------------------------------------------------------------------------

class TestProcessLogs:

    def test_returns_tuple(self):
        result = process_logs(SAMPLE_LOGS)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_entries_and_summary(self):
        entries, summary = process_logs(SAMPLE_LOGS)
        assert isinstance(entries, list)
        assert isinstance(summary, str)

    def test_clean_logs_return_empty_entries(self):
        entries, summary = process_logs(CLEAN_LOGS)
        assert entries == []
        assert "No relevant" in summary

    def test_respects_max_lines(self):
        # Build a log with 50 error lines
        big_log = "\n".join(
            [f"2024-05-01T10:{i:02d}:00 ERROR [app] Error number {i}" for i in range(50)]
        )
        entries, _ = process_logs(big_log, max_lines=10)
        assert len(entries) <= 10