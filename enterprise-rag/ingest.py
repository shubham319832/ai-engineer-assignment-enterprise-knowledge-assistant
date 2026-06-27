"""Document ingestion pipeline for building the local FAISS vector store."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from utils.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentChunker,
)
from utils.embeddings import EmbeddingModel
from utils.loader import PDFLoader

logger = logging.getLogger(__name__)


class IngestionError(RuntimeError):
    """Raised when the ingestion pipeline cannot build a vector store."""


class DocumentLoader(Protocol):
    """Protocol for document loaders used by the ingestion service."""

    def load(self) -> list[Document]:
        """Load source documents."""


class Chunker(Protocol):
    """Protocol for document chunkers used by the ingestion service."""

    def split(self, documents: list[Document]) -> list[Document]:
        """Split source documents into chunks."""


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers used by FAISS."""

    @property
    def embeddings(self) -> Embeddings:
        """Return a LangChain-compatible embeddings object."""


class PersistableVectorStore(Protocol):
    """Protocol for vector stores that can be persisted locally."""

    def save_local(self, folder_path: str) -> None:
        """Persist the vector store to disk."""


@dataclass(frozen=True)
class IngestionResult:
    """Summary of a completed ingestion run."""

    documents_loaded: int
    chunks_created: int
    vectorstore_dir: Path


def create_faiss_vectorstore(
    documents: list[Document],
    embeddings: Embeddings,
) -> PersistableVectorStore:
    """Create a FAISS vector store from chunked documents."""
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError as exc:
        raise IngestionError(
            "langchain-community and faiss-cpu are required for ingestion. "
            "Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    return FAISS.from_documents(documents, embeddings)


class IngestionPipeline:
    """Load PDFs, chunk text, embed chunks, and persist a FAISS index."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: Chunker,
        embedding_provider: EmbeddingProvider,
        vectorstore_dir: str | Path = "vectorstore",
        *,
        vectorstore_factory=create_faiss_vectorstore,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vectorstore_dir = Path(vectorstore_dir)
        self.vectorstore_factory = vectorstore_factory

    def run(self, *, rebuild: bool = False) -> IngestionResult:
        """Run the ingestion pipeline and save the FAISS index locally."""
        logger.info("Starting ingestion pipeline")

        documents = self.loader.load()
        if not documents:
            raise IngestionError("No documents were loaded for ingestion")

        chunks = self.chunker.split(documents)
        if not chunks:
            raise IngestionError("No chunks were created for ingestion")

        if rebuild:
            self._clear_vectorstore()

        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Creating FAISS vector store from %d chunks", len(chunks))
        try:
            vectorstore = self.vectorstore_factory(
                chunks,
                self.embedding_provider.embeddings,
            )
            vectorstore.save_local(str(self.vectorstore_dir))
        except Exception as exc:
            logger.exception("Failed to create or save FAISS vector store")
            raise IngestionError("Failed to create or save FAISS vector store") from exc

        logger.info("Saved FAISS vector store to %s", self.vectorstore_dir)
        return IngestionResult(
            documents_loaded=len(documents),
            chunks_created=len(chunks),
            vectorstore_dir=self.vectorstore_dir,
        )

    def _clear_vectorstore(self) -> None:
        """Remove an existing vector store before a rebuild."""
        if not self.vectorstore_dir.exists():
            return

        resolved = self.vectorstore_dir.resolve()
        if resolved == Path.cwd().resolve() or resolved.parent == resolved:
            raise IngestionError(f"Unsafe vectorstore path for rebuild: {resolved}")

        logger.info("Rebuilding vector store: clearing %s", self.vectorstore_dir)
        if self.vectorstore_dir.is_file():
            self.vectorstore_dir.unlink()
            return

        shutil.rmtree(self.vectorstore_dir)


def build_pipeline(
    data_dir: str | Path,
    vectorstore_dir: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IngestionPipeline:
    """Build the production ingestion pipeline."""
    return IngestionPipeline(
        loader=PDFLoader(data_dir=data_dir),
        chunker=DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ),
        embedding_provider=EmbeddingModel(),
        vectorstore_dir=vectorstore_dir,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ingestion."""
    parser = argparse.ArgumentParser(
        description="Build a FAISS vector store from PDFs in the data directory."
    )
    parser.add_argument(
        "--data-dir",
        default=os.getenv("DATA_DIR", "data"),
        help="Directory containing PDF files.",
    )
    parser.add_argument(
        "--vectorstore-dir",
        default=os.getenv("VECTORSTORE_DIR", "vectorstore"),
        help="Directory where the FAISS index will be saved.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Maximum chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Chunk overlap in characters.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear the existing vector store before ingestion.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """Configure application logging from the environment."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def main() -> None:
    """Run document ingestion from the command line."""
    load_dotenv()
    configure_logging()
    args = parse_args()

    pipeline = build_pipeline(
        data_dir=args.data_dir,
        vectorstore_dir=args.vectorstore_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    result = pipeline.run(rebuild=args.rebuild)
    logger.info(
        "Ingestion complete: %d documents, %d chunks, vectorstore=%s",
        result.documents_loaded,
        result.chunks_created,
        result.vectorstore_dir,
    )


if __name__ == "__main__":
    main()
