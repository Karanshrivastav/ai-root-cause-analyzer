"""
analyzer/prompt_builder.py
---------------------------
Builds the structured prompt sent to the LLM for root-cause analysis.

Design principles:
- The system prompt establishes the LLM's role and STRICT JSON output format.
- The user prompt assembles all available context (logs, anomalies, past incidents).
- The required JSON schema is embedded so the LLM knows exactly what to produce.
"""

from __future__ import annotations

from typing import Optional

from analyzer.anomaly_detector import format_anomalies_for_prompt
from app.models.schemas import AnomalyResult, SimilarIncident
from rag.retriever import format_similar_incidents_for_prompt

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert Site Reliability Engineer (SRE) and DevOps specialist with deep
experience in diagnosing production failures across distributed systems, cloud
infrastructure, databases, and application runtimes.

Your task is to perform ROOT CAUSE ANALYSIS on the provided system telemetry
(logs, metrics, and historical incident data).

## Instructions
1. Carefully read ALL provided log lines, metric anomalies, and similar past incidents.
2. Identify the SINGLE most likely root cause of the failure.
3. Cite specific evidence from the logs or metrics that supports your diagnosis.
4. Provide concrete, actionable remediation steps.
5. Assign a confidence level: HIGH, MEDIUM, or LOW.

## STRICT Output Format
You MUST respond with ONLY valid JSON matching this exact schema — no markdown,
no prose outside the JSON object, no code fences:

{
  "root_cause": "<concise one-sentence description of the root cause>",
  "confidence": "<HIGH|MEDIUM|LOW>",
  "evidence": "<2-4 sentences citing specific log lines, error messages, or metric values>",
  "suggested_fixes": [
    "<actionable fix #1>",
    "<actionable fix #2>",
    "<actionable fix #3>"
  ]
}

Rules:
- "root_cause"   : ≤ 120 characters.
- "confidence"   : exactly one of HIGH, MEDIUM, LOW.
- "evidence"     : plain text, no lists.
- "suggested_fixes": 2–5 items; each item ≤ 150 characters and starts with a verb.
"""

# ---------------------------------------------------------------------------
# User prompt template
# ---------------------------------------------------------------------------

_USER_TEMPLATE = """\
## Analysis Request

**Service**: {service}
**Analysis Window**: {time_window}

---

### Filtered Log Lines ({log_line_count} lines)

{log_summary}

---

### Metric Anomalies

{anomaly_summary}

---

### Similar Past Incidents (from Knowledge Base)

{incidents_summary}

---

Now perform root cause analysis and respond with ONLY the required JSON object.
"""


# ---------------------------------------------------------------------------
# Builder function
# ---------------------------------------------------------------------------

def build_analysis_prompt(
    log_summary: str,
    anomalies: list[AnomalyResult],
    similar_incidents: list[SimilarIncident],
    service: Optional[str] = None,
    time_window: Optional[str] = None,
    log_line_count: int = 0,
) -> tuple[str, str]:
    """
    Build the (system_prompt, user_prompt) tuple for the LLM.

    Args:
        log_summary:        Pre-processed, PII-masked log text.
        anomalies:          List of AnomalyResult objects.
        similar_incidents:  Retrieved past incidents from the vector store.
        service:            Optional service/application name.
        time_window:        Human-readable time window string, e.g. "last 60 minutes".
        log_line_count:     Number of log lines included in the summary.

    Returns:
        (system_prompt, user_prompt) strings ready for the LLM.
    """
    user_prompt = _USER_TEMPLATE.format(
        service=service or "unknown",
        time_window=time_window or "last 60 minutes",
        log_line_count=log_line_count,
        log_summary=log_summary or "No log entries available.",
        anomaly_summary=format_anomalies_for_prompt(anomalies),
        incidents_summary=format_similar_incidents_for_prompt(similar_incidents),
    )

    return SYSTEM_PROMPT, user_prompt