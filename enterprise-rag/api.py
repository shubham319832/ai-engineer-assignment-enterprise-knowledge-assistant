"""FastAPI entrypoint for the Enterprise Knowledge Assistant."""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag import EnterpriseRAG, RAGError, RAGResponse
from utils.llm import LLMError
from utils.retriever import DEFAULT_TOP_K, RetrievalError

logger = logging.getLogger(__name__)

load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)


app = FastAPI(
    title="Enterprise Knowledge Assistant",
    description="RAG API for answering questions over enterprise documents.",
    version="0.1.0",
)


class AskRequest(BaseModel):
    """Request payload for answering a question."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, description="Question to answer.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional number of chunks to retrieve.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only questions."""
        if not value.strip():
            raise ValueError("question cannot be empty")
        return value.strip()


class SourceResponse(BaseModel):
    """Source citation returned by the API."""

    document: str
    page: int | None = None
    confidence: float | None = None


class AskResponse(BaseModel):
    """Response payload for a RAG answer."""

    answer: str
    sources: list[SourceResponse]
    confidence: float | None = None


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return a simple health check for deployment probes."""
    return {"status": "ok"}


@app.get("/ask", response_class=HTMLResponse)
def ask_form() -> str:
    """Return a small browser form for manually testing the POST endpoint."""
    return """
    <!doctype html>
    <html lang="en">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Enterprise Knowledge Assistant API</title>
      <style>
        body { font-family: Arial, sans-serif; margin: 2rem; max-width: 820px; }
        textarea, input { width: 100%; box-sizing: border-box; margin: .5rem 0 1rem; padding: .65rem; }
        button { padding: .65rem 1rem; cursor: pointer; }
        pre { background: #f6f8fa; padding: 1rem; overflow: auto; border-radius: 8px; }
      </style>
    </head>
    <body>
      <h1>Enterprise Knowledge Assistant API</h1>
      <p>Use this page to send a POST request to <code>/ask</code>.</p>
      <label for="question">Question</label>
      <textarea id="question" rows="4">What is the password policy?</textarea>
      <label for="topK">Top K</label>
      <input id="topK" type="number" min="1" max="10" value="4" />
      <button onclick="askQuestion()">Ask</button>
      <h2>Response</h2>
      <pre id="response">Waiting for a question...</pre>
      <p>Swagger docs: <a href="/docs">/docs</a></p>
      <script>
        async function askQuestion() {
          const question = document.getElementById("question").value;
          const topK = Number(document.getElementById("topK").value);
          const responseBox = document.getElementById("response");
          responseBox.textContent = "Loading...";
          try {
            const response = await fetch("/ask", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question, top_k: topK })
            });
            const data = await response.json();
            responseBox.textContent = JSON.stringify(data, null, 2);
          } catch (error) {
            responseBox.textContent = String(error);
          }
        }
      </script>
    </body>
    </html>
    """


@lru_cache(maxsize=1)
def get_rag() -> EnterpriseRAG:
    """Return a cached production RAG service."""
    return EnterpriseRAG(top_k=int(os.getenv("RETRIEVAL_TOP_K", str(DEFAULT_TOP_K))))


def to_ask_response(response: RAGResponse) -> AskResponse:
    """Convert a domain response to an API response model."""
    return AskResponse(
        answer=response.answer,
        confidence=response.confidence,
        sources=[
            SourceResponse(
                document=source.document,
                page=source.page,
                confidence=source.confidence,
            )
            for source in response.sources
        ],
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    rag: EnterpriseRAG = Depends(get_rag),
) -> AskResponse:
    """Answer a question using the enterprise RAG pipeline."""
    try:
        response = rag.ask(request.question, top_k=request.top_k)
        return to_ask_response(response)
    except RAGError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RetrievalError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected API failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unexpected server error",
        ) from exc
