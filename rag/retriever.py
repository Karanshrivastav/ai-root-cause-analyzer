"""
rag/retriever.py
----------------
RAG retrieval logic: converts a query string into an embedding, then fetches
the most similar past incidents from the vector store.

This module is the main interface used by the analyzer engine – callers
do not need to know about embeddings or ChromaDB directly.
"""

from __future__ import annotations

from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import SimilarIncident
from rag.embeddings import get_embedding_service
from rag.vector_store import get_vector_store

logger = get_logger(__name__)


class IncidentRetriever:
    """
    Retrieves semantically similar past incidents for a given query.

    The retriever:
    1. Embeds the query text using the EmbeddingService.
    2. Queries the VectorStore for the top-K nearest neighbours.
    3. Returns incidents above the configured similarity threshold.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._embed_svc = get_embedding_service()
        self._store = get_vector_store()

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> list[SimilarIncident]:
        """
        Synchronous retrieval.

        Args:
            query:     Free-text query describing the current failure symptoms.
            top_k:     Maximum number of results to return.
            threshold: Minimum cosine similarity score to include a result.

        Returns:
            List of SimilarIncident objects sorted by similarity descending.
            Returns [] if the vector store is empty or query fails.
        """
        if not query.strip():
            logger.warning("retrieval_skipped", reason="empty_query")
            return []

        store_count = self._store.count()
        if store_count == 0:
            logger.info(
                "retrieval_skipped",
                reason="vector_store_empty",
                hint="Run: python scripts/ingest_incidents.py",
            )
            return []

        try:
            embedding = self._embed_svc.embed(query)
        except Exception as exc:
            logger.error("embedding_failed", error=str(exc))
            return []

        results = self._store.query_similar(
            query_embedding=embedding,
            top_k=top_k or self._settings.rag_top_k,
            similarity_threshold=threshold or self._settings.rag_similarity_threshold,
        )

        logger.info(
            "retrieval_complete",
            query_len=len(query),
            results_returned=len(results),
        )
        return results

    async def aretrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> list[SimilarIncident]:
        """
        Async retrieval (uses async embedding, sync ChromaDB query).

        ChromaDB's Python client is synchronous, so only the embedding
        call is truly async here.
        """
        if not query.strip():
            return []

        if self._store.count() == 0:
            logger.info("retrieval_skipped", reason="vector_store_empty")
            return []

        try:
            embedding = await self._embed_svc.aembed(query)
        except Exception as exc:
            logger.error("async_embedding_failed", error=str(exc))
            return []

        results = self._store.query_similar(
            query_embedding=embedding,
            top_k=top_k or self._settings.rag_top_k,
            similarity_threshold=threshold or self._settings.rag_similarity_threshold,
        )

        logger.info(
            "async_retrieval_complete",
            results_returned=len(results),
        )
        return results


def format_similar_incidents_for_prompt(incidents: list[SimilarIncident]) -> str:
    """
    Format a list of similar incidents as a compact text block suitable for
    inclusion in an LLM prompt.
    """
    if not incidents:
        return "No similar past incidents found in the knowledge base."

    lines = [f"Top {len(incidents)} similar past incident(s):"]
    for i, si in enumerate(incidents, 1):
        inc = si.incident
        lines.append(
            f"\n[Incident {i}] (similarity: {si.similarity_score:.0%})\n"
            f"  Title:      {inc.title}\n"
            f"  Severity:   {inc.severity}\n"
            f"  Root Cause: {inc.root_cause}\n"
            f"  Fix:        {inc.fix_applied}\n"
            f"  Tags:       {', '.join(inc.tags) if inc.tags else 'none'}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_retriever: Optional[IncidentRetriever] = None


def get_retriever() -> IncidentRetriever:
    """Return the application-wide IncidentRetriever singleton."""
    global _retriever
    if _retriever is None:
        _retriever = IncidentRetriever()
    return _retriever