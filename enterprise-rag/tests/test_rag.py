from langchain_core.documents import Document

from rag import EnterpriseRAG, RAGError, UNKNOWN_ANSWER
from utils.retriever import RetrievalResult

import pytest


class FakeRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.query: str | None = None
        self.top_k: int | None = None

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievalResult]:
        self.query = query
        self.top_k = top_k
        return self.results


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompt: str | None = None
        self.system_prompt: str | None = None

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        self.prompt = prompt
        self.system_prompt = system_prompt
        return self.answer


def _result(
    text: str,
    document: str,
    page: int,
    confidence: float,
) -> RetrievalResult:
    return RetrievalResult(
        document=Document(
            page_content=text,
            metadata={"document": document, "page": page},
        ),
        score=1.0 - confidence,
        confidence=confidence,
    )


def test_ask_builds_grounded_prompt_and_returns_sources() -> None:
    results = [
        _result("Employees must use MFA for VPN access.", "security.pdf", 2, 0.9),
        _result("MFA exceptions require approval.", "security.pdf", 3, 0.7),
    ]
    retriever = FakeRetriever(results)
    llm = FakeLLM("Employees must use MFA for VPN access [security.pdf, page 2].")
    rag = EnterpriseRAG(retriever=retriever, llm=llm, top_k=2)

    response = rag.ask("What is required for VPN access?")

    assert retriever.query == "What is required for VPN access?"
    assert retriever.top_k == 2
    assert response.answer == "Employees must use MFA for VPN access [security.pdf, page 2]."
    assert response.confidence == 0.8
    assert len(response.sources) == 2
    assert response.sources[0].document == "security.pdf"
    assert response.sources[0].page == 2
    assert llm.prompt is not None
    assert "Employees must use MFA" in llm.prompt
    assert "Use only the retrieved context" in llm.prompt
    assert llm.system_prompt is not None
    assert "Do not invent" in llm.system_prompt


def test_ask_returns_unknown_answer_when_no_context_is_retrieved() -> None:
    rag = EnterpriseRAG(retriever=FakeRetriever([]), llm=FakeLLM("unused"))

    response = rag.ask("Who is the CEO?")

    assert response.answer == UNKNOWN_ANSWER
    assert response.sources == []
    assert response.confidence is None


def test_ask_deduplicates_sources() -> None:
    results = [
        _result("First chunk", "policy.pdf", 1, 0.8),
        _result("Second chunk from same page", "policy.pdf", 1, 0.6),
    ]
    rag = EnterpriseRAG(retriever=FakeRetriever(results), llm=FakeLLM("Answer"))

    response = rag.ask("Question")

    assert len(response.sources) == 1
    assert response.sources[0].confidence == 0.8


def test_ask_rejects_empty_question() -> None:
    rag = EnterpriseRAG(retriever=FakeRetriever([]), llm=FakeLLM("unused"))

    with pytest.raises(RAGError, match="Question cannot be empty"):
        rag.ask(" ")


def test_rag_validates_top_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        EnterpriseRAG(retriever=FakeRetriever([]), llm=FakeLLM("unused"), top_k=0)
