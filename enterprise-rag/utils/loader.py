"""PDF loading utilities for enterprise document ingestion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from langchain_core.documents import Document

if TYPE_CHECKING:
    import fitz

logger = logging.getLogger(__name__)


class PDFLoadError(RuntimeError):
    """Raised when no usable PDF content can be loaded."""


class PDFLoader:
    """Load PDF files into LangChain documents with page-level metadata."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)

    def load(self) -> list[Document]:
        """Load all PDF files in the configured data directory."""
        pdf_paths = self._discover_pdfs()
        if not pdf_paths:
            logger.warning("No PDF files found in %s", self.data_dir)
            return []

        documents: list[Document] = []
        for pdf_path in pdf_paths:
            documents.extend(self.load_file(pdf_path))

        if not documents:
            raise PDFLoadError(
                f"No readable text was extracted from PDFs in {self.data_dir}"
            )

        logger.info("Loaded %d page documents from %d PDFs", len(documents), len(pdf_paths))
        return documents

    def load_file(self, pdf_path: str | Path) -> list[Document]:
        """Load a single PDF into one document per non-empty page.

        Corrupted or unreadable PDFs are logged and skipped so one bad file does
        not stop ingestion for the rest of the enterprise document collection.
        """
        path = Path(pdf_path)
        logger.info("Loading PDF: %s", path)

        try:
            import fitz
        except ImportError as exc:
            raise PDFLoadError(
                "PyMuPDF is required for PDF loading. Install project dependencies "
                "with `pip install -r requirements.txt`."
            ) from exc

        try:
            with fitz.open(path) as pdf:
                return list(self._extract_pages(path, pdf))
        except (fitz.FileDataError, fitz.EmptyFileError, RuntimeError, OSError) as exc:
            logger.exception("Failed to load PDF %s: %s", path, exc)
            return []

    def _discover_pdfs(self) -> list[Path]:
        """Return PDF paths in deterministic order."""
        if not self.data_dir.exists():
            logger.warning("Data directory does not exist: %s", self.data_dir)
            return []

        if not self.data_dir.is_dir():
            logger.error("Data path is not a directory: %s", self.data_dir)
            return []

        return sorted(self.data_dir.glob("*.pdf"))

    def _extract_pages(self, path: Path, pdf: "fitz.Document") -> Iterable[Document]:
        """Extract text from every non-empty page in a PDF."""
        metadata = self._document_metadata(path, pdf)

        for page_index in range(pdf.page_count):
            page = pdf.load_page(page_index)
            text = page.get_text("text").strip()
            page_number = page_index + 1

            if not text:
                logger.debug("Skipping empty page %s in %s", page_number, path.name)
                continue

            yield Document(
                page_content=text,
                metadata={
                    **metadata,
                    "page": page_number,
                    "page_index": page_index,
                },
            )

    @staticmethod
    def _document_metadata(path: Path, pdf: "fitz.Document") -> dict[str, object]:
        """Build stable metadata for every extracted page."""
        pdf_metadata = pdf.metadata or {}
        return {
            "source": str(path),
            "document": path.name,
            "file_name": path.name,
            "file_stem": path.stem,
            "total_pages": pdf.page_count,
            "title": pdf_metadata.get("title") or path.stem,
            "author": pdf_metadata.get("author") or None,
            "subject": pdf_metadata.get("subject") or None,
        }


def load_pdfs(data_dir: str | Path = "data") -> list[Document]:
    """Convenience function for loading all PDFs from a directory."""
    return PDFLoader(data_dir=data_dir).load()
