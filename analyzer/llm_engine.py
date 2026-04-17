"""
analyzer/llm_engine.py
-----------------------
LLM integration layer using LangChain + OpenAI GPT-4o.

Responsibilities:
- Manage the LangChain ChatOpenAI client.
- Send the structured prompt and parse the JSON response.
- Validate that the response matches the RootCauseAnalysis schema.
- Fall back to a structured error response if parsing fails.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from tenacity import retry, stop_after_attempt, wait_exponential

from analyzer.prompt_builder import build_analysis_prompt
from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import (
    AnomalyResult,
    ConfidenceLevel,
    RootCauseAnalysis,
    SimilarIncident,
)

logger = get_logger(__name__)


class LLMEngine:
    """
    Wraps a LangChain ChatOpenAI model and orchestrates the analysis prompt.

    The engine is stateless: each call to `analyse` is independent.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._llm = None

    def _get_llm(self):
        """Lazy-initialise the LangChain LLM client."""
        if self._llm is not None:
            return self._llm

        try:
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self._settings.openai_model,
                temperature=self._settings.openai_temperature,
                max_tokens=self._settings.openai_max_tokens,
                api_key=self._settings.openai_api_key,
                # Request JSON mode for newer models
                model_kwargs={"response_format": {"type": "json_object"}},
            )
            logger.info("llm_client_initialized", model=self._settings.openai_model)
            return self._llm

        except ImportError as exc:
            raise RuntimeError(
                "langchain-openai is required: pip install langchain-openai"
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to initialise LLM client: {exc}") from exc

    # ------------------------------------------------------------------
    # Main analysis method
    # ------------------------------------------------------------------

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def analyse(
        self,
        log_summary: str,
        anomalies: list[AnomalyResult],
        similar_incidents: list[SimilarIncident],
        service: Optional[str] = None,
        time_window: Optional[str] = None,
        log_line_count: int = 0,
    ) -> RootCauseAnalysis:
        """
        Run root-cause analysis via the LLM.

        Args:
            log_summary:       Pre-processed log text.
            anomalies:         Detected metric anomalies.
            similar_incidents: Retrieved past incidents (RAG context).
            service:           Service name (for prompt context).
            time_window:       Time window description.
            log_line_count:    Number of log lines (for prompt context).

        Returns:
            RootCauseAnalysis Pydantic model.
        """
        system_prompt, user_prompt = build_analysis_prompt(
            log_summary=log_summary,
            anomalies=anomalies,
            similar_incidents=similar_incidents,
            service=service,
            time_window=time_window,
            log_line_count=log_line_count,
        )

        logger.info(
            "llm_analysis_started",
            model=self._settings.openai_model,
            log_lines=log_line_count,
            anomalies=len(anomalies),
            similar_incidents=len(similar_incidents),
        )

        llm = self._get_llm()

        try:
            from langchain_core.messages import HumanMessage, SystemMessage

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]

            response = await llm.ainvoke(messages)
            raw_content = response.content

            logger.debug("llm_raw_response", length=len(raw_content))

            analysis = _parse_llm_response(raw_content)
            logger.info(
                "llm_analysis_complete",
                root_cause=analysis.root_cause[:80],
                confidence=analysis.confidence,
                fixes_count=len(analysis.suggested_fixes),
            )
            return analysis

        except Exception as exc:
            logger.error("llm_analysis_failed", error=str(exc))
            return _error_fallback(str(exc))

    @property
    def model_name(self) -> str:
        return self._settings.openai_model


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------

def _parse_llm_response(content: str) -> RootCauseAnalysis:
    """
    Parse the raw LLM string into a RootCauseAnalysis model.

    Handles:
    - Clean JSON  {"root_cause": ...}
    - JSON wrapped in markdown fences  ```json\n{...}\n```
    - Partial/malformed JSON (best-effort extraction)
    """
    # Strip markdown fences if present
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.DOTALL)
    stripped = stripped.strip()

    # Try direct parse
    try:
        data = json.loads(stripped)
        return _dict_to_analysis(data)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object embedded in surrounding text
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return _dict_to_analysis(data)
        except json.JSONDecodeError:
            pass

    logger.warning("llm_response_parse_failed", raw=content[:200])
    return _error_fallback("Could not parse LLM response as JSON")


def _dict_to_analysis(data: dict) -> RootCauseAnalysis:
    """Map a parsed JSON dict to a RootCauseAnalysis, normalising fields."""
    confidence_raw = str(data.get("confidence", "LOW")).upper()
    confidence_map = {"HIGH": ConfidenceLevel.HIGH, "MEDIUM": ConfidenceLevel.MEDIUM, "LOW": ConfidenceLevel.LOW}
    confidence = confidence_map.get(confidence_raw, ConfidenceLevel.LOW)

    fixes = data.get("suggested_fixes", data.get("fixes", []))
    if isinstance(fixes, str):
        fixes = [fixes]

    return RootCauseAnalysis(
        root_cause=str(data.get("root_cause", "Unknown root cause")),
        confidence=confidence,
        evidence=str(data.get("evidence", "No evidence provided")),
        suggested_fixes=[str(f) for f in fixes] if fixes else ["Review logs manually"],
    )


def _error_fallback(reason: str) -> RootCauseAnalysis:
    """Return a safe fallback when the LLM call or parsing fails."""
    return RootCauseAnalysis(
        root_cause="Analysis failed – LLM or parsing error",
        confidence=ConfidenceLevel.LOW,
        evidence=f"Error: {reason}",
        suggested_fixes=[
            "Check OPENAI_API_KEY is set and valid",
            "Review application logs for detailed error",
            "Retry the analysis or inspect logs manually",
        ],
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_llm_engine: Optional[LLMEngine] = None


def get_llm_engine() -> LLMEngine:
    """Return the application-wide LLMEngine singleton."""
    global _llm_engine
    if _llm_engine is None:
        _llm_engine = LLMEngine()
    return _llm_engine