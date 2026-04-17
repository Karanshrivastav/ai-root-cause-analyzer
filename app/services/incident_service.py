"""
app/services/incident_service.py
---------------------------------
Service layer for managing past incidents in the vector store.
Provides CRUD-like operations used by API routes and ingestion scripts.
"""

from __future__ import annotations

from typing import Optional

from app.core.logging import get_logger
from app.models.schemas import IncidentListResponse, PastIncident
from rag.embeddings import get_embedding_service
from rag.vector_store import get_vector_store

logger = get_logger(__name__)


class IncidentService:
    """Manages the lifecycle of past incidents in the vector knowledge base."""

    def __init__(self) -> None:
        self._store = get_vector_store()
        self._embed_svc = get_embedding_service()

    def add_incident(self, incident: PastIncident) -> bool:
        """
        Embed and persist a single incident.

        Returns True if the incident was successfully stored.
        """
        try:
            document_text = (
                f"{incident.title} {incident.description} "
                f"{incident.root_cause} {incident.fix_applied}"
            )
            embedding = self._embed_svc.embed(document_text)
            success = self._store.add_incident(incident, embedding)

            if success:
                logger.info("incident_stored", id=incident.id, title=incident.title)
            return success

        except Exception as exc:
            logger.error("incident_store_failed", error=str(exc))
            return False

    def add_incidents_batch(self, incidents: list[PastIncident]) -> int:
        """
        Bulk-add incidents. Returns the number successfully stored.
        """
        if not incidents:
            return 0

        try:
            texts = [
                f"{inc.title} {inc.description} {inc.root_cause} {inc.fix_applied}"
                for inc in incidents
            ]
            embeddings = self._embed_svc.embed_batch(texts)
            count = self._store.add_incidents_batch(incidents, embeddings)
            logger.info("incidents_bulk_stored", count=count)
            return count
        except Exception as exc:
            logger.error("bulk_store_failed", error=str(exc))
            return 0

    def list_incidents(self) -> IncidentListResponse:
        """Return all stored incidents."""
        incidents = self._store.list_all()
        return IncidentListResponse(total=len(incidents), incidents=incidents)

    def get_count(self) -> int:
        """Return the total number of stored incidents."""
        return self._store.count()

    def clear_all(self) -> bool:
        """Remove all incidents from the knowledge base. Irreversible."""
        logger.warning("clearing_all_incidents")
        return self._store.delete_all()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_incident_service: Optional[IncidentService] = None


def get_incident_service() -> IncidentService:
    """Return the application-wide IncidentService singleton."""
    global _incident_service
    if _incident_service is None:
        _incident_service = IncidentService()
    return _incident_service