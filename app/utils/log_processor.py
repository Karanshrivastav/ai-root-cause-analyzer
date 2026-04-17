"""
app/utils/log_processor.py
--------------------------
Utilities to parse, filter, deduplicate, and summarise raw log text.

Pipeline:
  raw text  ──►  parse_log_lines()
             ──►  filter_relevant_lines()   (ERROR / CRITICAL / EXCEPTION)
             ──►  deduplicate_lines()
             ──►  truncate_to_limit()
             ──►  summarise_log_block()     (optional light pre-summary)
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import LogEntry, LogLevel
from app.utils.pii_masker import mask_pii

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Covers most common log timestamp formats:
#   2024-05-01T13:22:01.123Z
#   2024-05-01 13:22:01,456
#   01/May/2024:13:22:01
_TIMESTAMP_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?)"
    r"|(\d{2}/\w+/\d{4}:\d{2}:\d{2}:\d{2})"
)

_LEVEL_RE = re.compile(
    r"\b(DEBUG|INFO|NOTICE|WARNING|WARN|ERROR|CRITICAL|CRIT|EXCEPTION|FATAL)\b",
    re.IGNORECASE,
)

_RELEVANT_LEVELS = {
    "ERROR", "CRITICAL", "CRIT", "EXCEPTION", "FATAL",
    "TRACEBACK", "STACKTRACE",
}

# Detect Python tracebacks / Java stack traces
_TRACEBACK_RE = re.compile(
    r"(Traceback \(most recent call last\)|"
    r"\w+Error:|"
    r"\w+Exception:|"
    r"at \w+\.\w+\(.*\.java:\d+\)|"
    r"caused by:|"
    r"java\.lang\.\w+Exception)",
    re.IGNORECASE,
)

# Common service/host extraction
_SERVICE_RE = re.compile(r"\b(?:service|app|component)[=: ]+([A-Za-z0-9_\-]+)", re.I)
_HOST_RE = re.compile(r"\b(?:host|hostname|node)[=: ]+([A-Za-z0-9_\-\.]+)", re.I)

# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_log_lines(raw_text: str) -> list[LogEntry]:
    """
    Parse raw multi-line log text into a list of LogEntry objects.
    Lines that cannot be parsed get level=INFO and the full line as message.
    """
    entries: list[LogEntry] = []
    lines = raw_text.splitlines()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Apply PII masking before any processing
        line = mask_pii(line)

        # Extract timestamp
        ts_match = _TIMESTAMP_RE.search(line)
        try:
            ts_str = ts_match.group(0) if ts_match else None
            timestamp = _parse_timestamp(ts_str) if ts_str else datetime.utcnow()
        except Exception:
            timestamp = datetime.utcnow()

        # Extract log level
        level_match = _LEVEL_RE.search(line)
        raw_level = level_match.group(1).upper() if level_match else "INFO"
        level = _normalise_level(raw_level)

        # Try to detect traceback lines even if no explicit level keyword
        if not level_match and _TRACEBACK_RE.search(line):
            level = LogLevel.EXCEPTION

        # Extract service / host hints
        svc_match = _SERVICE_RE.search(line)
        host_match = _HOST_RE.search(line)

        entries.append(
            LogEntry(
                timestamp=timestamp,
                level=level,
                message=line,
                service=svc_match.group(1) if svc_match else None,
                host=host_match.group(1) if host_match else None,
                raw=line,
            )
        )

    logger.debug("log_lines_parsed", total=len(entries))
    return entries


def _parse_timestamp(ts_str: str) -> datetime:
    """Best-effort timestamp parser."""
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S,%f",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%d/%b/%Y:%H:%M:%S",
    ):
        try:
            return datetime.strptime(ts_str.rstrip("Z"), fmt.rstrip("Z"))
        except ValueError:
            continue
    return datetime.utcnow()


def _normalise_level(raw: str) -> LogLevel:
    mapping = {
        "WARN": LogLevel.WARNING,
        "CRIT": LogLevel.CRITICAL,
        "FATAL": LogLevel.CRITICAL,
        "NOTICE": LogLevel.INFO,
        "EXCEPTION": LogLevel.EXCEPTION,
    }
    return mapping.get(raw, LogLevel(raw) if raw in LogLevel._value2member_map_ else LogLevel.INFO)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def filter_relevant_lines(entries: list[LogEntry]) -> list[LogEntry]:
    """
    Keep only lines that are ERROR, CRITICAL, EXCEPTION / FATAL,
    or that contain traceback markers.
    """
    relevant = [
        e for e in entries
        if (
            e.level.upper() in _RELEVANT_LEVELS
            or _TRACEBACK_RE.search(e.message or "")
        )
    ]
    logger.debug(
        "log_lines_filtered",
        before=len(entries),
        after=len(relevant),
    )
    return relevant


def deduplicate_lines(entries: list[LogEntry], window: int = 5) -> list[LogEntry]:
    """
    Remove near-duplicate consecutive log lines.
    *window* is the lookahead for deduplication.

    Strategy: strip timestamps and counters, then compare message bodies.
    """
    if not entries:
        return entries

    seen_messages: list[str] = []
    deduped: list[LogEntry] = []

    # Strip dynamic parts (timestamps, IDs, numbers) for comparison
    _noise_re = re.compile(r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}[^\s]*|\b[0-9a-f\-]{36}\b|\d+)\b")

    for entry in entries:
        normalised = _noise_re.sub("X", entry.message or "").strip()
        if normalised not in seen_messages[-window:]:
            deduped.append(entry)
            seen_messages.append(normalised)

    logger.debug("log_lines_deduped", before=len(entries), after=len(deduped))
    return deduped


def truncate_to_limit(entries: list[LogEntry], max_lines: Optional[int] = None) -> list[LogEntry]:
    """
    Truncate entry list to *max_lines* (from config if not specified).
    Keeps the MOST RECENT entries (tail).
    """
    limit = max_lines or get_settings().log_max_lines
    if len(entries) <= limit:
        return entries
    truncated = entries[-limit:]
    logger.info("log_lines_truncated", original=len(entries), kept=limit)
    return truncated


# ---------------------------------------------------------------------------
# Summarisation helper (lightweight – before sending to LLM)
# ---------------------------------------------------------------------------

def summarise_log_block(entries: list[LogEntry]) -> str:
    """
    Produce a compact text summary of *entries* for inclusion in an LLM prompt.
    Format:
        <timestamp> [LEVEL] <message>
        ...
    Also prepends a brief statistics header.
    """
    if not entries:
        return "No relevant log entries found."

    level_counts: Counter = Counter(e.level.upper() for e in entries)
    services = {e.service for e in entries if e.service}

    header_parts = [
        f"Log summary ({len(entries)} relevant lines):",
        f"  Levels: {dict(level_counts)}",
    ]
    if services:
        header_parts.append(f"  Services: {', '.join(sorted(services))}")

    lines = ["\n".join(header_parts), "─" * 60]
    for entry in entries:
        ts = entry.timestamp.strftime("%Y-%m-%dT%H:%M:%S")
        lines.append(f"[{ts}] [{entry.level.upper():>9}] {entry.message}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience: full pipeline
# ---------------------------------------------------------------------------

def process_logs(raw_text: str, max_lines: Optional[int] = None) -> tuple[list[LogEntry], str]:
    """
    Full processing pipeline.

    Returns:
        (filtered_entries, summarised_text)
    """
    entries = parse_log_lines(raw_text)
    relevant = filter_relevant_lines(entries)
    deduped = deduplicate_lines(relevant)
    truncated = truncate_to_limit(deduped, max_lines)
    summary = summarise_log_block(truncated)
    return truncated, summary