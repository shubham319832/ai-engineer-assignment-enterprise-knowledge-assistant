"""Vector-store retrieval utilities for semantic search."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from utils.embeddings import EmbeddingModel

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot be completed."""


class SearchableVectorStore(Protocol):
    """Protocol for vector stores that support similarity search with scores."""

    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_TOP_K,
    ) -> list[tuple[Document, float]]:
        """Return similar documents with raw vector-store scores."""


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk and its normalized metadata."""

    document: Document
    score: float | None
    confidence: float | None

    @property
    def content(self) -> str:
        """Return retrieved chunk text."""
        return self.document.page_content

    @property
    def source_document(self) -> str:
        """Return the source document name."""
        return str(
            self.document.metadata.get("document")
            or self.document.metadata.get("file_name")
            or "unknown"
        )

    @property
    def page(self) -> int | None:
        """Return the one-based source page number, if known."""
        value = self.document.metadata.get("page")
        if value is None:
            return None

        text_value = str(value)
        return int(text_value) if text_value.isdigit() else None


class FAISSRetriever:
    """Load a local FAISS vector store and run semantic search."""

    def __init__(
        self,
        vectorstore_dir: str | Path = "vectorstore",
        embeddings: Embeddings | None = None,
        *,
        top_k: int | None = None,
        vectorstore: SearchableVectorStore | None = None,
    ) -> None:
        self.vectorstore_dir = Path(vectorstore_dir)
        self.embeddings = embeddings
        self.top_k = (
            top_k
            if top_k is not None
            else int(os.getenv("RETRIEVAL_TOP_K", str(DEFAULT_TOP_K)))
        )
        self._vectorstore = vectorstore

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")

    @property
    def vectorstore(self) -> SearchableVectorStore:
        """Return the loaded vector store, loading it lazily if needed."""
        if self._vectorstore is None:
            self._vectorstore = self._load_vectorstore()
        return self._vectorstore

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve the most relevant chunks for a user query."""
        query = query.strip() if query else ""
        if not query:
            raise RetrievalError("Question cannot be empty")

        k = top_k if top_k is not None else self.top_k
        if k <= 0:
            raise ValueError("top_k must be greater than zero")

        logger.info("Retrieving top %d chunks for query", k)

        try:
            raw_results = self.vectorstore.similarity_search_with_score(query, k=k)
        except RetrievalError:
            raise
        except Exception as exc:
            logger.exception("Semantic retrieval failed")
            raise RetrievalError("Semantic retrieval failed") from exc

        results = [
            RetrievalResult(
                document=document,
                score=float(score) if score is not None else None,
                confidence=self._score_to_confidence(score),
            )
            for document, score in raw_results
        ]

        logger.info("Retrieved %d chunks", len(results))
        return results

    def _load_vectorstore(self) -> SearchableVectorStore:
        """Load a persisted FAISS index from disk."""
        self._validate_vectorstore()
        # The index can only exist after this model has been downloaded during
        # ingestion. Loading it offline avoids slow Hugging Face network retries
        # on the first question.
        embeddings = self.embeddings or EmbeddingModel(local_files_only=True).embeddings

        try:
            from langchain_community.vectorstores import FAISS
        except ImportError as exc:
            raise RetrievalError(
                "langchain-community and faiss-cpu are required for retrieval. "
                "Install dependencies with `pip install -r requirements.txt`."
            ) from exc

        logger.info("Loading FAISS vector store from %s", self.vectorstore_dir)
        try:
            return FAISS.load_local(
                str(self.vectorstore_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            logger.exception("Failed to load FAISS vector store")
            raise RetrievalError("Failed to load FAISS vector store") from exc

    def _validate_vectorstore(self) -> None:
        """Validate that the persisted FAISS files exist."""
        if not self.vectorstore_dir.exists():
            raise RetrievalError(
                f"Vector store not found at {self.vectorstore_dir}. Run ingestion first."
            )

        required_files = ["index.faiss", "index.pkl"]
        missing_files = [
            file_name
            for file_name in required_files
            if not (self.vectorstore_dir / file_name).exists()
        ]
        if missing_files:
            raise RetrievalError(
                "Vector store is incomplete. Missing files: "
                + ", ".join(missing_files)
                + ". Rebuild the index with `python ingest.py --rebuild`."
            )

    @staticmethod
    def _score_to_confidence(score: float | None) -> float | None:
        """Convert a FAISS distance-like score into a 0-1 confidence signal.

        LangChain FAISS returns lower scores for closer matches for common
        distance strategies. This transformation is intentionally conservative:
        it is useful for ranking/display, not a calibrated probability.
        """
        if score is None:
            return None

        value = float(score)
        if math.isnan(value) or math.isinf(value):
            return None
        if 0.0 <= value <= 1.0:
            return round(1.0 - value, 4)

        return round(1.0 / (1.0 + max(value, 0.0)), 4)


def retrieve_documents(
    query: str,
    *,
    vectorstore_dir: str | Path = "vectorstore",
    top_k: int | None = None,
) -> list[RetrievalResult]:
    """Convenience function for retrieving documents from the local FAISS index."""
    return FAISSRetriever(
        vectorstore_dir=vectorstore_dir,
        top_k=top_k,
    ).retrieve(query)
