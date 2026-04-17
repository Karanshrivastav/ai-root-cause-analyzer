"""
app/ingestion/elasticsearch_client.py
--------------------------------------
Async Elasticsearch / OpenSearch client for fetching log entries.
Falls back gracefully to an empty result set when the cluster is unreachable,
so the rest of the pipeline can still run on manually pasted logs.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class ElasticsearchClient:
    """
    Thin async wrapper around the elasticsearch-py client.

    Design notes:
    - Lazy initialisation: the ES client is created on first use.
    - All public methods catch connection errors and return empty results
      rather than propagating exceptions (resilient-by-default).
    - Supports both Elasticsearch and OpenSearch (same REST API surface).
    """

    def __init__(self) -> None:
        self._client = None
        self._settings = get_settings()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _get_client(self):
        """Lazy-initialise and return the underlying ES client."""
        if self._client is not None:
            return self._client

        try:
            from elasticsearch import AsyncElasticsearch

            kwargs: dict = {
                "hosts": [self._settings.elasticsearch_url],
                "verify_certs": self._settings.elasticsearch_verify_certs,
                "ssl_show_warn": False,
            }

            if self._settings.elasticsearch_username:
                kwargs["basic_auth"] = (
                    self._settings.elasticsearch_username,
                    self._settings.elasticsearch_password or "",
                )

            self._client = AsyncElasticsearch(**kwargs)
            logger.info(
                "elasticsearch_client_initialized",
                url=self._settings.elasticsearch_url,
            )
        except ImportError:
            logger.warning(
                "elasticsearch_package_missing",
                detail="Run: pip install elasticsearch",
            )
            self._client = None

        return self._client

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    async def ping(self) -> bool:
        """Return True if the Elasticsearch cluster is reachable."""
        client = self._get_client()
        if client is None:
            return False
        try:
            return await asyncio.wait_for(client.ping(), timeout=3.0)
        except Exception as exc:
            logger.warning("elasticsearch_ping_failed", error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Log fetching
    # ------------------------------------------------------------------

    async def fetch_logs(
        self,
        index: Optional[str] = None,
        lookback_minutes: Optional[int] = None,
        service: Optional[str] = None,
        levels: Optional[list[str]] = None,
        max_hits: int = 1000,
    ) -> list[str]:
        """
        Fetch raw log message strings from Elasticsearch.

        Args:
            index:             Index pattern (defaults to settings value).
            lookback_minutes:  How many minutes back to search.
            service:           Optional service name filter.
            levels:            Optional list of log levels to filter on.
            max_hits:          Maximum number of documents to return.

        Returns:
            List of raw log message strings (already formatted as text lines).
            Returns [] if the cluster is unreachable.
        """
        client = self._get_client()
        if client is None:
            logger.info("elasticsearch_skipped", reason="client_unavailable")
            return []

        index = index or self._settings.elasticsearch_index
        lookback_minutes = lookback_minutes or self._settings.log_lookback_minutes

        # Build query
        must_clauses: list[dict] = [
            {
                "range": {
                    "@timestamp": {
                        "gte": f"now-{lookback_minutes}m",
                        "lte": "now",
                    }
                }
            }
        ]

        if service:
            must_clauses.append({"term": {"service.keyword": service}})

        if levels:
            must_clauses.append(
                {"terms": {"log.level.keyword": [l.upper() for l in levels]}}
            )

        query = {
            "query": {"bool": {"must": must_clauses}},
            "sort": [{"@timestamp": {"order": "asc"}}],
            "size": max_hits,
            "_source": ["@timestamp", "message", "log.level", "service", "host.name"],
        }

        try:
            response = await asyncio.wait_for(
                client.search(index=index, body=query), timeout=10.0
            )
        except Exception as exc:
            logger.warning("elasticsearch_query_failed", error=str(exc))
            return []

        hits = response.get("hits", {}).get("hits", [])
        log_lines: list[str] = []

        for hit in hits:
            source = hit.get("_source", {})
            ts = source.get("@timestamp", "")
            level = source.get("log", {}).get("level", "INFO").upper()
            svc = source.get("service", "unknown")
            msg = source.get("message", "")
            host = source.get("host", {}).get("name", "")

            host_part = f" [{host}]" if host else ""
            log_lines.append(f"{ts} {level:>8} [{svc}]{host_part} {msg}")

        logger.info(
            "elasticsearch_logs_fetched",
            index=index,
            count=len(log_lines),
            lookback_minutes=lookback_minutes,
        )
        return log_lines

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Close the underlying HTTP connections."""
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass
            self._client = None


# ---------------------------------------------------------------------------
# Module-level singleton (import and use directly)
# ---------------------------------------------------------------------------

_client_instance: Optional[ElasticsearchClient] = None


def get_elasticsearch_client() -> ElasticsearchClient:
    """Return the application-wide ElasticsearchClient singleton."""
    global _client_instance
    if _client_instance is None:
        _client_instance = ElasticsearchClient()
    return _client_instance