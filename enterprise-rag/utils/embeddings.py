"""Embedding model utilities for semantic search."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be initialized or generated."""


class EmbeddingModel:
    """Lazy wrapper around the sentence-transformers embedding model."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        normalize_embeddings: bool = True,
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL,
        )
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.local_files_only = local_files_only
        self._embeddings: Embeddings | None = None

    @property
    def embeddings(self) -> Embeddings:
        """Return the initialized LangChain embeddings instance."""
        if self._embeddings is None:
            self._embeddings = self._build_embeddings()
        return self._embeddings

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for multiple document chunks."""
        clean_texts = [text.strip() for text in texts if text and text.strip()]
        if not clean_texts:
            raise EmbeddingError("No non-empty texts were provided for embedding")

        logger.info(
            "Generating embeddings for %d chunks with model %s",
            len(clean_texts),
            self.model_name,
        )

        try:
            return self.embeddings.embed_documents(clean_texts)
        except Exception as exc:
            logger.exception("Failed to generate document embeddings")
            raise EmbeddingError("Failed to generate document embeddings") from exc

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a user query."""
        if not query or not query.strip():
            raise EmbeddingError("Query cannot be empty")

        logger.debug("Generating query embedding with model %s", self.model_name)

        try:
            return self.embeddings.embed_query(query.strip())
        except Exception as exc:
            logger.exception("Failed to generate query embedding")
            raise EmbeddingError("Failed to generate query embedding") from exc

    def _build_embeddings(self) -> Embeddings:
        """Initialize the Hugging Face sentence-transformers adapter."""
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise EmbeddingError(
                "langchain-huggingface and sentence-transformers are required. "
                "Install dependencies with `pip install -r requirements.txt`."
            ) from exc

        logger.info("Initializing embedding model: %s", self.model_name)
        model_kwargs = {}
        if self.device:
            model_kwargs["device"] = self.device
        if self.local_files_only:
            model_kwargs["local_files_only"] = True

        try:
            return HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs=model_kwargs,
                encode_kwargs={"normalize_embeddings": self.normalize_embeddings},
            )
        except Exception as exc:
            logger.exception("Failed to initialize embedding model %s", self.model_name)
            raise EmbeddingError(
                f"Failed to initialize embedding model: {self.model_name}"
            ) from exc


def get_embeddings(model_name: str | None = None) -> Embeddings:
    """Return a LangChain-compatible embeddings instance."""
    return EmbeddingModel(model_name=model_name).embeddings


def embed_texts(
    texts: Sequence[str],
    model_name: str | None = None,
) -> list[list[float]]:
    """Convenience function for embedding document texts."""
    return EmbeddingModel(model_name=model_name).embed_documents(texts)
