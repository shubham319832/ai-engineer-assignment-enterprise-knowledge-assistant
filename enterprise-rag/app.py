"""Streamlit frontend for the Enterprise Knowledge Assistant."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from ingest import IngestionError, build_pipeline
from rag import EnterpriseRAG, RAGError, RAGResponse
from utils.loader import PDFLoadError
from utils.llm import LLMError
from utils.retriever import DEFAULT_TOP_K, FAISSRetriever, RetrievalError

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent


def project_path_from_env(env_name: str, default: str) -> Path:
    """Resolve project paths consistently, even when launched from another cwd."""
    value = Path(os.getenv(env_name, default))
    return value if value.is_absolute() else PROJECT_DIR / value


DATA_DIR = project_path_from_env("DATA_DIR", "data")
VECTORSTORE_DIR = project_path_from_env("VECTORSTORE_DIR", "vectorstore")


def configure_page() -> None:
    """Configure Streamlit page metadata and compact styling."""
    st.set_page_config(
        page_title="Enterprise Knowledge Assistant",
        page_icon="EK",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; max-width: 1120px; }
        [data-testid="stMetricValue"] { font-size: 1.35rem; }
        .source-row {
            border: 1px solid rgba(49, 51, 63, 0.16);
            border-radius: 8px;
            padding: 0.65rem 0.75rem;
            margin-bottom: 0.5rem;
        }
        .source-title { font-weight: 600; }
        .source-meta { color: rgba(49, 51, 63, 0.68); font-size: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    """Initialize chat history and settings in Streamlit session state."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("feedback", {})
    st.session_state.setdefault("top_k", DEFAULT_TOP_K)


@st.cache_resource(show_spinner=False)
def get_rag(top_k: int) -> EnterpriseRAG:
    """Cache the RAG pipeline across Streamlit reruns."""
    retriever = FAISSRetriever(vectorstore_dir=VECTORSTORE_DIR, top_k=top_k)
    return EnterpriseRAG(retriever=retriever, top_k=top_k)


def reset_rag_cache() -> None:
    """Clear cached RAG resources after index rebuilds or setting changes."""
    get_rag.clear()


def save_uploaded_pdfs(uploaded_files: list[Any], data_dir: Path = DATA_DIR) -> int:
    """Persist uploaded PDF files to the local data directory."""
    data_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for uploaded_file in uploaded_files:
        if not uploaded_file.name.lower().endswith(".pdf"):
            logger.warning("Skipping non-PDF upload: %s", uploaded_file.name)
            continue

        destination = data_dir / Path(uploaded_file.name).name
        destination.write_bytes(uploaded_file.getbuffer())
        saved += 1
        logger.info("Saved uploaded PDF to %s", destination)

    return saved


def rebuild_vectorstore(data_dir: Path, vectorstore_dir: Path) -> None:
    """Run ingestion from the Streamlit sidebar."""
    pipeline = build_pipeline(data_dir=data_dir, vectorstore_dir=vectorstore_dir)
    pipeline.run(rebuild=True)
    reset_rag_cache()


def render_sidebar() -> int:
    """Render sidebar controls and return the selected top-K value."""
    with st.sidebar:
        st.header("Workspace")
        top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=st.session_state.top_k)
        st.session_state.top_k = top_k

        st.divider()
        st.subheader("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("Save uploads", use_container_width=True):
                saved_count = save_uploaded_pdfs(uploaded_files)
                st.success(f"Saved {saved_count} PDF file(s).")

        try:
            import fitz  # noqa: F401
        except ImportError:
            st.warning(
                "PDF ingestion dependency missing. Install project dependencies "
                "with `pip install -r requirements.txt` before rebuilding."
            )

        if st.button("Rebuild index", use_container_width=True):
            with st.spinner("Building vector index..."):
                try:
                    rebuild_vectorstore(DATA_DIR, VECTORSTORE_DIR)
                    st.success("Vector index rebuilt.")
                except (PDFLoadError, IngestionError, ValueError) as exc:
                    logger.exception("Failed to rebuild vector index")
                    st.error(str(exc))
                except Exception:
                    logger.exception("Unexpected failure while rebuilding vector index")
                    st.error(
                        "Could not rebuild the vector index. Check that dependencies "
                        "are installed, PDFs are valid, and the embedding model can load."
                    )

        st.divider()
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.feedback = {}
            st.rerun()

    return top_k


def render_header() -> None:
    """Render the app header."""
    st.title("Enterprise Knowledge Assistant")
    st.caption("Grounded answers with document citations")

    missing_index_files = [
        file_name
        for file_name in ("index.faiss", "index.pkl")
        if not (VECTORSTORE_DIR / file_name).exists()
    ]
    if missing_index_files:
        st.warning(
            "No vector index is ready yet. Upload PDFs in the sidebar, click "
            "Save uploads, then click Rebuild index before asking questions."
        )


def render_message(message: dict[str, Any]) -> None:
    """Render a chat message with optional source citations."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        response = message.get("response")
        if message["role"] == "assistant" and response:
            render_sources(response)
            render_feedback(message["id"])


def render_sources(response: dict[str, Any]) -> None:
    """Render response confidence and source citations."""
    confidence = response.get("confidence")
    sources = response.get("sources", [])

    columns = st.columns([1, 3])
    with columns[0]:
        if confidence is not None:
            st.metric("Retrieval confidence", f"{confidence:.2f}")
        else:
            st.metric("Retrieval confidence", "N/A")

    with columns[1]:
        if not sources:
            st.info("No source citations returned.")
            return

        st.markdown("**Sources**")
        for source in sources:
            page = source.get("page")
            page_label = f"Page {page}" if page is not None else "Page unknown"
            source_confidence = source.get("confidence")
            confidence_label = (
                f"Confidence {source_confidence:.2f}"
                if source_confidence is not None
                else "Confidence N/A"
            )
            st.markdown(
                f"""
                <div class="source-row">
                    <div class="source-title">{source["document"]}</div>
                    <div class="source-meta">{page_label} | {confidence_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_feedback(message_id: str) -> None:
    """Render lightweight feedback controls for an assistant answer."""
    current = st.session_state.feedback.get(message_id)
    columns = st.columns([1, 1, 6])

    with columns[0]:
        if st.button("Helpful", key=f"helpful_{message_id}", use_container_width=True):
            st.session_state.feedback[message_id] = "helpful"

    with columns[1]:
        if st.button("Not helpful", key=f"not_helpful_{message_id}", use_container_width=True):
            st.session_state.feedback[message_id] = "not_helpful"

    if current:
        with columns[2]:
            st.caption(f"Feedback recorded: {current.replace('_', ' ')}")


def response_to_dict(response: RAGResponse) -> dict[str, Any]:
    """Convert a RAG response into a session-state-friendly dict."""
    return {
        "answer": response.answer,
        "confidence": response.confidence,
        "sources": [asdict(source) for source in response.sources],
    }


def append_user_message(question: str) -> None:
    """Append a user message to chat history."""
    st.session_state.messages.append(
        {
            "id": f"user_{len(st.session_state.messages)}",
            "role": "user",
            "content": question,
        }
    )


def append_assistant_message(answer: str, response: dict[str, Any] | None = None) -> None:
    """Append an assistant message to chat history."""
    st.session_state.messages.append(
        {
            "id": f"assistant_{len(st.session_state.messages)}",
            "role": "assistant",
            "content": answer,
            "response": response,
        }
    )


def answer_question(question: str, top_k: int) -> None:
    """Run the RAG pipeline for a submitted question."""
    append_user_message(question)

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                response = get_rag(top_k).ask(question, top_k=top_k)
                response_dict = response_to_dict(response)
                st.markdown(response.answer)
                render_sources(response_dict)
                append_assistant_message(response.answer, response_dict)
            except (RAGError, RetrievalError, LLMError, ValueError) as exc:
                logger.exception("Failed to answer question")
                error_message = str(exc)
                st.error(error_message)
                append_assistant_message(error_message)
            except Exception as exc:
                logger.exception("Unexpected failure while answering question")
                error_message = (
                    "Something went wrong while answering. Check that PDFs are "
                    "uploaded, the vector index has been rebuilt, and GROQ_API_KEY "
                    "is set in .env."
                )
                st.error(error_message)
                append_assistant_message(error_message)


def main() -> None:
    """Run the Streamlit application."""
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    configure_page()
    initialize_state()
    top_k = render_sidebar()
    render_header()

    for message in st.session_state.messages:
        render_message(message)

    question = st.chat_input("Ask a question about your enterprise documents")
    if question:
        answer_question(question, top_k)


if __name__ == "__main__":
    main()
