"""RAG orchestration layer for grounded enterprise Q&A."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv

from utils.llm import GroqLLM
from utils.retriever import DEFAULT_TOP_K, FAISSRetriever, RetrievalResult

logger = logging.getLogger(__name__)

UNKNOWN_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = """You are an Enterprise Knowledge Assistant.
Answer questions using only the provided context.
If the answer is not present in the context, say exactly:
"I don't know based on the provided documents."
Keep answers concise and factual.
Include citations using the provided source labels, such as [security.pdf, page 3].
Do not invent policies, numbers, names, dates, or sources."""


class RAGError(RuntimeError):
    """Raised when the RAG pipeline cannot answer a question."""


class Retriever(Protocol):
    """Protocol for retrieval components."""

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievalResult]:
        """Retrieve relevant context chunks."""


class LLM(Protocol):
    """Protocol for generation components."""

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Generate an answer from a grounded prompt."""


@dataclass(frozen=True)
class SourceCitation:
    """Citation metadata for an answer source."""

    document: str
    page: int | None
    confidence: float | None = None


@dataclass(frozen=True)
class RAGResponse:
    """Structured response returned by the RAG assistant."""

    answer: str
    sources: list[SourceCitation]
    confidence: float | None


class EnterpriseRAG:
    """Coordinate retrieval, prompt construction, and LLM answer generation."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: LLM | None = None,
        *,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        self.retriever = retriever or FAISSRetriever(top_k=top_k)
        self.llm = llm or GroqLLM()
        self.top_k = top_k

    def ask(self, question: str, *, top_k: int | None = None) -> RAGResponse:
        """Answer a user question using retrieved enterprise document context."""
        question = question.strip() if question else ""
        if not question:
            raise RAGError("Question cannot be empty")

        logger.info("Answering RAG question")
        results = self.retriever.retrieve(question, top_k=top_k or self.top_k)
        if not results:
            return RAGResponse(answer=UNKNOWN_ANSWER, sources=[], confidence=None)

        prompt = self._build_prompt(question, results)
        answer = self.llm.generate(prompt, system_prompt=SYSTEM_PROMPT)
        sources = self._deduplicate_sources(results)
        confidence = self._aggregate_confidence(results)

        return RAGResponse(
            answer=answer,
            sources=sources,
            confidence=confidence,
        )

    def _build_prompt(self, question: str, results: list[RetrievalResult]) -> str:
        """Build the grounded user prompt from retrieved chunks."""
        context = "\n\n".join(
            self._format_context_chunk(index, result)
            for index, result in enumerate(results, start=1)
        )
        return f"""Question:
{question}

Retrieved context:
{context}

Instructions:
- Use only the retrieved context.
- If the context does not contain the answer, respond with:
  {UNKNOWN_ANSWER}
- Cite every factual claim with the source label from the relevant chunk.
- Keep the answer concise."""

    @staticmethod
    def _format_context_chunk(index: int, result: RetrievalResult) -> str:
        """Format a retrieved chunk with a citation-ready source label."""
        page_label = (
            f"page {result.page}" if result.page is not None else "page unknown"
        )
        confidence_label = (
            f", confidence {result.confidence:.2f}"
            if result.confidence is not None
            else ""
        )
        source_label = f"{result.source_document}, {page_label}"
        return (
            f"[Chunk {index}: {source_label}{confidence_label}]\n"
            f"{result.content}"
        )

    @staticmethod
    def _deduplicate_sources(results: list[RetrievalResult]) -> list[SourceCitation]:
        """Return unique sources in retrieval order."""
        seen: set[tuple[str, int | None]] = set()
        sources: list[SourceCitation] = []

        for result in results:
            key = (result.source_document, result.page)
            if key in seen:
                continue

            seen.add(key)
            sources.append(
                SourceCitation(
                    document=result.source_document,
                    page=result.page,
                    confidence=result.confidence,
                )
            )

        return sources

    @staticmethod
    def _aggregate_confidence(results: list[RetrievalResult]) -> float | None:
        """Average available retrieval confidences for API/UI display."""
        values = [
            result.confidence
            for result in results
            if result.confidence is not None
        ]
        if not values:
            return None

        return round(sum(values) / len(values), 4)


def load_prompt_template(path: str | Path = "prompts/rag_prompt.md") -> str:
    """Load the external RAG prompt template if present."""
    prompt_path = Path(path)
    return prompt_path.read_text(encoding="utf-8")


def ask_question(question: str, *, top_k: int = DEFAULT_TOP_K) -> RAGResponse:
    """Convenience function for answering a single question."""
    load_dotenv()
    return EnterpriseRAG(top_k=top_k).ask(question)
