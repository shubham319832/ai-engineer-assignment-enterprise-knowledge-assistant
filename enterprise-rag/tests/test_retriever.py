from pathlib import Path

import pytest
from langchain_core.documents import Document

from utils.retriever import FAISSRetriever, RetrievalError, RetrievalResult


class FakeVectorStore:
    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self.results = results
        self.last_query: str | None = None
        self.last_k: int | None = None

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        self.last_query = query
        self.last_k = k
        return self.results[:k]


class FailingVectorStore:
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
    ) -> list[tuple[Document, float]]:
        raise RuntimeError("backend failure")


def test_retrieve_returns_ranked_results_with_source_metadata() -> None:
    document = Document(
        page_content="Password rotation is required every 90 days.",
        metadata={"document": "security.pdf", "page": 7},
    )
    vectorstore = FakeVectorStore([(document, 0.25)])
    retriever = FAISSRetriever(vectorstore=vectorstore, top_k=3)

    results = retriever.retrieve(" password policy ")

    assert len(results) == 1
    assert vectorstore.last_query == "password policy"
    assert vectorstore.last_k == 3
    assert results[0].content == "Password rotation is required every 90 days."
    assert results[0].source_document == "security.pdf"
    assert results[0].page == 7
    assert results[0].score == 0.25
    assert results[0].confidence == 0.75


def test_retrieve_allows_configurable_top_k() -> None:
    documents = [
        Document(page_content="A", metadata={}),
        Document(page_content="B", metadata={}),
    ]
    vectorstore = FakeVectorStore([(documents[0], 2.0), (documents[1], 3.0)])
    retriever = FAISSRetriever(vectorstore=vectorstore, top_k=1)

    results = retriever.retrieve("query", top_k=2)

    assert len(results) == 2
    assert vectorstore.last_k == 2
    assert results[0].confidence == 0.3333


def test_retrieve_rejects_empty_question() -> None:
    retriever = FAISSRetriever(vectorstore=FakeVectorStore([]))

    with pytest.raises(RetrievalError, match="Question cannot be empty"):
        retriever.retrieve(" ")


def test_retriever_validates_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        FAISSRetriever(vectorstore=FakeVectorStore([]), top_k=0)


def test_validate_vectorstore_reports_missing_directory(tmp_path: Path) -> None:
    retriever = FAISSRetriever(vectorstore_dir=tmp_path / "missing")

    with pytest.raises(RetrievalError, match="Vector store not found"):
        _ = retriever.vectorstore


def test_validate_vectorstore_reports_missing_files(tmp_path: Path) -> None:
    vectorstore_dir = tmp_path / "vectorstore"
    vectorstore_dir.mkdir()
    (vectorstore_dir / "index.faiss").write_text("fake", encoding="utf-8")
    retriever = FAISSRetriever(vectorstore_dir=vectorstore_dir)

    with pytest.raises(RetrievalError, match="index.pkl"):
        _ = retriever.vectorstore


def test_retrieve_preserves_vectorstore_validation_errors(tmp_path: Path) -> None:
    vectorstore_dir = tmp_path / "vectorstore"
    vectorstore_dir.mkdir()
    retriever = FAISSRetriever(vectorstore_dir=vectorstore_dir)

    with pytest.raises(RetrievalError, match="index.faiss"):
        retriever.retrieve("Question")


def test_retrieve_wraps_backend_search_errors() -> None:
    retriever = FAISSRetriever(vectorstore=FailingVectorStore())

    with pytest.raises(RetrievalError, match="Semantic retrieval failed"):
        retriever.retrieve("Question")


def test_retrieval_result_handles_missing_page() -> None:
    result = RetrievalResult(
        document=Document(page_content="Text", metadata={"file_name": "fallback.pdf"}),
        score=None,
        confidence=None,
    )

    assert result.source_document == "fallback.pdf"
    assert result.page is None
