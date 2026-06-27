import pytest
from langchain_core.documents import Document

from utils.chunking import ChunkingError, DocumentChunker, chunk_documents


def test_chunk_documents_preserves_metadata_and_adds_chunk_fields() -> None:
    document = Document(
        page_content=("Alpha beta gamma. " * 30).strip(),
        metadata={"document": "handbook.pdf", "page": 3},
    )

    chunks = chunk_documents([document], chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 1
    assert chunks[0].metadata["document"] == "handbook.pdf"
    assert chunks[0].metadata["page"] == 3
    assert chunks[0].metadata["chunk_id"] == "handbook.pdf:p3:c0"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["chunk_size"] == len(chunks[0].page_content)
    assert "start_index" in chunks[0].metadata


def test_chunker_rejects_empty_documents() -> None:
    with pytest.raises(ChunkingError, match="No documents"):
        DocumentChunker().split([])


def test_chunker_validates_configuration() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        DocumentChunker(chunk_size=0)

    with pytest.raises(ValueError, match="chunk_overlap"):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


def test_chunk_overlap_keeps_context_between_neighboring_chunks() -> None:
    text = " ".join(f"token{i}" for i in range(80))
    document = Document(
        page_content=text,
        metadata={"document": "runbook.pdf", "page": 1},
    )

    chunks = chunk_documents([document], chunk_size=90, chunk_overlap=25)

    assert len(chunks) > 1
    assert chunks[1].metadata["start_index"] < chunks[0].metadata["start_index"] + len(
        chunks[0].page_content
    )
