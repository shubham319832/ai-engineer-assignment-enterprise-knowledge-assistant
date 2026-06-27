from fastapi.testclient import TestClient

from api import app, get_rag
from rag import RAGError, RAGResponse, SourceCitation
from utils.llm import LLMError
from utils.retriever import RetrievalError


class FakeRAG:
    def __init__(self, response: RAGResponse | None = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.question: str | None = None
        self.top_k: int | None = None

    def ask(self, question: str, *, top_k: int | None = None) -> RAGResponse:
        self.question = question
        self.top_k = top_k
        if self.error:
            raise self.error
        assert self.response is not None
        return self.response


def _client(fake_rag: FakeRAG | None = None) -> TestClient:
    app.dependency_overrides.clear()
    if fake_rag is not None:
        app.dependency_overrides[get_rag] = lambda: fake_rag
    return TestClient(app)


def test_health_check_returns_ok() -> None:
    client = _client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_ask_returns_browser_form() -> None:
    client = _client()

    response = client.get("/ask")

    assert response.status_code == 200
    assert "Enterprise Knowledge Assistant API" in response.text
    assert "fetch(\"/ask\"" in response.text


def test_ask_returns_answer_sources_and_confidence() -> None:
    fake_rag = FakeRAG(
        response=RAGResponse(
            answer="Use MFA.",
            sources=[SourceCitation(document="security.pdf", page=3, confidence=0.92)],
            confidence=0.92,
        )
    )
    client = _client(fake_rag)

    response = client.post("/ask", json={"question": " How do users authenticate? ", "top_k": 3})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Use MFA.",
        "sources": [
            {
                "document": "security.pdf",
                "page": 3,
                "confidence": 0.92,
            }
        ],
        "confidence": 0.92,
    }
    assert fake_rag.question == "How do users authenticate?"
    assert fake_rag.top_k == 3


def test_ask_rejects_empty_question() -> None:
    client = _client(FakeRAG())

    response = client.post("/ask", json={"question": " "})

    assert response.status_code == 422


def test_ask_maps_rag_errors_to_400() -> None:
    client = _client(FakeRAG(error=RAGError("Question cannot be empty")))

    response = client.post("/ask", json={"question": "Question"})

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty"


def test_ask_maps_retrieval_errors_to_503() -> None:
    client = _client(FakeRAG(error=RetrievalError("Vector store not found")))

    response = client.post("/ask", json={"question": "Question"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Vector store not found"


def test_ask_maps_llm_errors_to_502() -> None:
    client = _client(FakeRAG(error=LLMError("Missing GROQ_API_KEY")))

    response = client.post("/ask", json={"question": "Question"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Missing GROQ_API_KEY"
