"""
rag/embeddings.py
-----------------
Thin wrapper around the OpenAI embeddings API (text-embedding-3-small).
Provides both sync and async helpers, plus a retry decorator.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _get_openai_client():
    """Lazy-import and instantiate the OpenAI client."""
    try:
        from openai import OpenAI
        settings = get_settings()
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        return OpenAI(api_key=settings.openai_api_key)
    except ImportError:
        raise RuntimeError("openai package is required: pip install openai")


def _get_async_openai_client():
    """Lazy-import and instantiate the async OpenAI client."""
    try:
        from openai import AsyncOpenAI
        settings = get_settings()
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        return AsyncOpenAI(api_key=settings.openai_api_key)
    except ImportError:
        raise RuntimeError("openai package is required: pip install openai")


class EmbeddingService:
    """
    Generates dense vector embeddings for text using OpenAI.

    Features:
    - Automatic retry with exponential back-off on transient errors.
    - Batch embedding for lists of texts (more efficient than one-by-one).
    - Both sync (`embed`) and async (`aembed`) interfaces.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._model = self._settings.openai_embedding_model

    # ------------------------------------------------------------------
    # Sync
    # ------------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def embed(self, text: str) -> list[float]:
        """
        Embed a single text string.

        Returns:
            List of floats representing the embedding vector.
        """
        client = _get_openai_client()
        text = text.replace("\n", " ").strip()

        response = client.embeddings.create(
            input=[text],
            model=self._model,
        )
        vector = response.data[0].embedding
        logger.debug("embedding_created", model=self._model, dimensions=len(vector))
        return vector

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts in a single API call (much more efficient).

        Returns:
            List of embedding vectors in the same order as *texts*.
        """
        if not texts:
            return []

        client = _get_openai_client()
        cleaned = [t.replace("\n", " ").strip() for t in texts]

        response = client.embeddings.create(
            input=cleaned,
            model=self._model,
        )
        # API guarantees ordering by index
        sorted_data = sorted(response.data, key=lambda d: d.index)
        vectors = [d.embedding for d in sorted_data]

        logger.info(
            "batch_embedding_created",
            model=self._model,
            count=len(vectors),
            dimensions=len(vectors[0]) if vectors else 0,
        )
        return vectors

    # ------------------------------------------------------------------
    # Async
    # ------------------------------------------------------------------

    async def aembed(self, text: str) -> list[float]:
        """Async version of embed()."""
        client = _get_async_openai_client()
        text = text.replace("\n", " ").strip()

        response = await client.embeddings.create(
            input=[text],
            model=self._model,
        )
        return response.data[0].embedding

    async def aembed_batch(self, texts: list[str]) -> list[list[float]]:
        """Async version of embed_batch()."""
        if not texts:
            return []

        client = _get_async_openai_client()
        cleaned = [t.replace("\n", " ").strip() for t in texts]

        response = await client.embeddings.create(
            input=cleaned,
            model=self._model,
        )
        sorted_data = sorted(response.data, key=lambda d: d.index)
        return [d.embedding for d in sorted_data]


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Return the application-wide EmbeddingService singleton."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service