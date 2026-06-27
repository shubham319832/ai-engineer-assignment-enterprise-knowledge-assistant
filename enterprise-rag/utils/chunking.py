"""Document chunking utilities for retrieval-ready text segments."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from langchain_core.documents import Document

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - kept for older LangChain installations.
    from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


class ChunkingError(ValueError):
    """Raised when documents cannot be chunked."""


class DocumentChunker:
    """Split loaded documents into semantically useful chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,
        )

    def split(self, documents: Sequence[Document]) -> list[Document]:
        """Split documents into chunks while preserving citation metadata.

        RecursiveCharacterTextSplitter is used because enterprise PDFs often
        contain mixed structures: paragraphs, bullets, tables, and hard line
        breaks. It tries larger semantic boundaries first, then falls back to
        smaller separators. Around 800 characters keeps chunks focused for
        retrieval, while 150 characters of overlap reduces answer loss when a
        fact spans two neighboring chunks.
        """
        if not documents:
            raise ChunkingError("No documents were provided for chunking")

        logger.info(
            "Chunking %d documents with chunk_size=%d and overlap=%d",
            len(documents),
            self.chunk_size,
            self.chunk_overlap,
        )

        chunks = self._splitter.split_documents(list(documents))
        if not chunks:
            raise ChunkingError("Chunking produced no chunks")

        for index, chunk in enumerate(chunks):
            chunk.metadata = {
                **chunk.metadata,
                "chunk_id": self._build_chunk_id(chunk, index),
                "chunk_index": index,
                "chunk_size": len(chunk.page_content),
            }

        logger.info("Created %d chunks", len(chunks))
        return chunks

    @staticmethod
    def _build_chunk_id(chunk: Document, index: int) -> str:
        """Create a stable, readable chunk identifier for debugging and citations."""
        document = str(chunk.metadata.get("document") or "document")
        page = chunk.metadata.get("page", "unknown")
        return f"{document}:p{page}:c{index}"


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Convenience function for chunking loaded documents."""
    return DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ).split(documents)
