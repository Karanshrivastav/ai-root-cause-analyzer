"""
rag/vector_store.py
--------------------
ChromaDB-backed vector store for persisting and querying past incidents.

Responsibilities:
- Initialise the ChromaDB collection at startup (create if not exists).
- Add incidents (with embeddings generated externally).
- Query for top-K similar incidents given a query embedding.
- Provide health-check and count utilities.
"""

from __future__ import annotations

import json
from typing import Any, Optional
from uuid import uuid4

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import PastIncident, SimilarIncident

logger = get_logger(__name__)


class VectorStore:
    """
    Manages the ChromaDB collection for incident embeddings.

    ChromaDB stores:
      - Document: combined text representation of the incident (used for
        display / context; the actual embedding is passed separately).
      - Embedding: float vector from the EmbeddingService.
      - Metadata: serialised PastIncident fields (for reconstruction).
      - ID: incident.id (UUID string).
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client = None
        self._collection = None

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _ensure_client(self) -> bool:
        """
        Lazily initialise ChromaDB client and collection.
        Returns True if successful, False otherwise.
        """
        if self._collection is not None:
            return True

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=self._settings.chroma_persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )

            self._collection = self._client.get_or_create_collection(
                name=self._settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},  # cosine similarity
            )
            logger.info(
                "chromadb_collection_ready",
                collection=self._settings.chroma_collection_name,
                persist_dir=self._settings.chroma_persist_dir,
                count=self._collection.count(),
            )
            return True

        except ImportError:
            logger.error("chromadb_package_missing", detail="pip install chromadb")
            return False
        except Exception as exc:
            logger.error("chromadb_init_failed", error=str(exc))
            return False

    def is_healthy(self) -> bool:
        """Return True if ChromaDB is reachable and the collection is ready."""
        return self._ensure_client()

    def count(self) -> int:
        """Return the number of incidents stored in ChromaDB."""
        if not self._ensure_client():
            return 0
        try:
            return self._collection.count()
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_incident(self, incident: PastIncident, embedding: list[float]) -> bool:
        """
        Persist a single incident + its embedding.

        Returns True if successful.
        """
        if not self._ensure_client():
            return False

        doc_text = _incident_to_document(incident)
        metadata = _incident_to_metadata(incident)

        try:
            self._collection.upsert(
                ids=[incident.id],
                documents=[doc_text],
                embeddings=[embedding],
                metadatas=[metadata],
            )
            logger.debug("incident_added_to_vectorstore", incident_id=incident.id)
            return True
        except Exception as exc:
            logger.error(
                "incident_add_failed",
                incident_id=incident.id,
                error=str(exc),
            )
            return False

    def add_incidents_batch(
        self,
        incidents: list[PastIncident],
        embeddings: list[list[float]],
    ) -> int:
        """
        Bulk-upsert incidents. Returns the number of successfully added records.
        """
        if not self._ensure_client():
            return 0
        if len(incidents) != len(embeddings):
            raise ValueError("incidents and embeddings must have the same length")

        ids = [inc.id for inc in incidents]
        docs = [_incident_to_document(inc) for inc in incidents]
        metas = [_incident_to_metadata(inc) for inc in incidents]

        try:
            self._collection.upsert(
                ids=ids,
                documents=docs,
                embeddings=embeddings,
                metadatas=metas,
            )
            logger.info("incidents_bulk_added", count=len(incidents))
            return len(incidents)
        except Exception as exc:
            logger.error("bulk_add_failed", error=str(exc))
            return 0

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> list[SimilarIncident]:
        """
        Find the top-K most similar past incidents for *query_embedding*.

        Args:
            query_embedding:      Dense vector from the EmbeddingService.
            top_k:                Number of results (defaults to settings).
            similarity_threshold: Minimum similarity to include in results.

        Returns:
            List of SimilarIncident objects, sorted by similarity descending.
        """
        if not self._ensure_client():
            return []

        settings = self._settings
        k = top_k or settings.rag_top_k
        threshold = similarity_threshold or settings.rag_similarity_threshold

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, max(self._collection.count(), 1)),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.error("vectorstore_query_failed", error=str(exc))
            return []

        ids = results.get("ids", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        similar: list[SimilarIncident] = []
        for meta, dist in zip(metadatas, distances):
            # ChromaDB cosine distance ∈ [0, 2]; similarity = 1 - dist/2
            similarity = 1.0 - (dist / 2.0)
            if similarity < threshold:
                continue

            try:
                incident = _metadata_to_incident(meta)
                similar.append(
                    SimilarIncident(incident=incident, similarity_score=round(similarity, 4))
                )
            except Exception as exc:
                logger.warning("incident_deserialization_failed", error=str(exc))

        similar.sort(key=lambda s: s.similarity_score, reverse=True)
        logger.info("vector_query_complete", returned=len(similar), threshold=threshold)
        return similar

    # ------------------------------------------------------------------
    # Delete / Reset
    # ------------------------------------------------------------------

    def delete_all(self) -> bool:
        """Remove all incidents from the collection."""
        if not self._ensure_client():
            return False
        try:
            self._client.delete_collection(self._settings.chroma_collection_name)
            self._collection = None
            self._ensure_client()  # recreate empty
            logger.warning("vectorstore_cleared")
            return True
        except Exception as exc:
            logger.error("vectorstore_clear_failed", error=str(exc))
            return False

    def list_all(self) -> list[PastIncident]:
        """Return all stored incidents (without embeddings)."""
        if not self._ensure_client():
            return []
        try:
            result = self._collection.get(include=["metadatas"])
            return [_metadata_to_incident(m) for m in result.get("metadatas", [])]
        except Exception as exc:
            logger.error("vectorstore_list_failed", error=str(exc))
            return []


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _incident_to_document(incident: PastIncident) -> str:
    """Create a human-readable document string for an incident."""
    return (
        f"Title: {incident.title}\n"
        f"Description: {incident.description}\n"
        f"Root Cause: {incident.root_cause}\n"
        f"Fix Applied: {incident.fix_applied}\n"
        f"Tags: {', '.join(incident.tags)}"
    )


def _incident_to_metadata(incident: PastIncident) -> dict[str, Any]:
    """Serialize an incident to a flat ChromaDB metadata dict."""
    return {
        "id": incident.id,
        "title": incident.title,
        "description": incident.description,
        "root_cause": incident.root_cause,
        "fix_applied": incident.fix_applied,
        "service": incident.service or "",
        "severity": str(incident.severity),
        "tags": json.dumps(incident.tags),
        "occurred_at": incident.occurred_at.isoformat() if incident.occurred_at else "",
        "resolved_at": incident.resolved_at.isoformat() if incident.resolved_at else "",
    }


def _metadata_to_incident(meta: dict[str, Any]) -> PastIncident:
    """Reconstruct a PastIncident from ChromaDB metadata."""
    from datetime import datetime

    def parse_dt(val: str):
        return datetime.fromisoformat(val) if val else None

    return PastIncident(
        id=meta.get("id", str(uuid4())),
        title=meta.get("title", "Unknown"),
        description=meta.get("description", ""),
        root_cause=meta.get("root_cause", ""),
        fix_applied=meta.get("fix_applied", ""),
        service=meta.get("service") or None,
        severity=meta.get("severity", "MEDIUM"),
        tags=json.loads(meta.get("tags", "[]")),
        occurred_at=parse_dt(meta.get("occurred_at", "")),
        resolved_at=parse_dt(meta.get("resolved_at", "")),
    )


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    """Return the application-wide VectorStore singleton."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store