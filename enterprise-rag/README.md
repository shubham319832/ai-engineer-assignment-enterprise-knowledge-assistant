# Enterprise Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) application that answers questions from enterprise PDF documents. It combines local semantic retrieval with Groq-hosted language models and returns document, page, and retrieval-confidence citations.

## Features

- Loads multiple PDFs while preserving file and page metadata
- Skips corrupted or unreadable PDFs with structured logging
- Splits text with `RecursiveCharacterTextSplitter` using 800-character chunks and 150-character overlap
- Generates local embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- Stores and reloads a local FAISS index
- Supports configurable top-K semantic retrieval
- Uses a grounded prompt that restricts answers to retrieved context
- Returns `I don't know based on the provided documents.` when evidence is unavailable
- Provides a Streamlit chat UI with upload, rebuild, citations, confidence, history, and feedback controls
- Provides a validated FastAPI `POST /ask` endpoint
- Handles missing documents, indexes, API keys, invalid questions, retrieval failures, and LLM failures
- Includes unit and integration-style tests for the application layers

## Architecture

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI"]
    U --> API["FastAPI"]
    UI --> RAG["EnterpriseRAG service"]
    API --> RAG
    RAG --> RET["FAISS retriever"]
    RET --> EMB["MiniLM query embedding"]
    RET --> VS[("Local FAISS index")]
    RAG --> PROMPT["Grounded prompt"]
    PROMPT --> LLM["Groq LLM"]
    LLM --> RAG
    RAG --> OUT["Answer, citations, confidence"]

    PDF["PDF files"] --> LOAD["PyMuPDF loader"]
    LOAD --> SPLIT["Recursive text splitter"]
    SPLIT --> DOCEMB["MiniLM document embeddings"]
    DOCEMB --> VS
```

See [architecture/architecture.md](architecture/architecture.md) for component responsibilities and detailed ingestion and query flows.

## Project Structure

```text
enterprise-rag/
|-- app.py                  # Streamlit frontend
|-- api.py                  # FastAPI application
|-- ingest.py               # PDF-to-FAISS ingestion CLI
|-- rag.py                  # RAG orchestration and grounded response models
|-- requirements.txt
|-- .env.example
|-- data/                   # Source PDFs; not committed
|-- vectorstore/            # Generated FAISS index; not committed
|-- prompts/
|   `-- rag_prompt.md       # Prompt documentation
|-- utils/
|   |-- loader.py           # Resilient PDF loading
|   |-- chunking.py         # Recursive text splitting
|   |-- embeddings.py       # Sentence Transformer adapter
|   |-- retriever.py        # FAISS loading and semantic search
|   `-- llm.py              # Groq chat-model adapter
|-- architecture/
|   `-- architecture.md     # Detailed Mermaid architecture
`-- tests/                  # Automated test suite
```

## Prerequisites

- Python 3.11 or newer
- A [Groq API key](https://console.groq.com/keys)
- Internet access for the first embedding-model download and Groq requests

## Installation

Run commands from the `enterprise-rag` directory.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and create the local environment file:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Edit `.env` and replace `your_groq_api_key_here` with your Groq API key. Never commit `.env`.

## Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | None | Secret used to call Groq |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq chat model |
| `GROQ_TEMPERATURE` | No | `0.1` | Generation randomness from 0 to 2 |
| `GROQ_MAX_TOKENS` | No | `800` | Maximum generated tokens |
| `GROQ_TIMEOUT_SECONDS` | No | `20` | Provider request timeout |
| `GROQ_MAX_RETRIES` | No | `1` | Provider retry count |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model identifier |
| `DATA_DIR` | No | `data` | Directory containing source PDFs |
| `VECTORSTORE_DIR` | No | `vectorstore` | Directory containing the FAISS index |
| `RETRIEVAL_TOP_K` | No | `4` | Default number of retrieved chunks |
| `LOG_LEVEL` | No | `INFO` | Python logging level |

## Build the Vector Index

Place one or more PDFs in `data/`, then run:

```bash
python ingest.py --rebuild
```

The first run downloads the embedding model. The command extracts page-level text, creates overlapping chunks, embeds them, and writes `index.faiss` and `index.pkl` to `vectorstore/`.

Custom ingestion settings are supported:

```bash
python ingest.py --rebuild --data-dir data --vectorstore-dir vectorstore --chunk-size 800 --chunk-overlap 150
```

The Streamlit sidebar can also save uploaded PDFs and rebuild the index. Rebuild after adding, replacing, or removing documents.

## Run Streamlit

```bash
streamlit run app.py
```

Open `http://127.0.0.1:8501`, ask a question, and expand the returned source information. The first question can be slower while the local embedding model initializes.

## Run FastAPI

```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Available routes:

- `GET /health` - deployment health check
- `GET /ask` - browser-based manual test form
- `POST /ask` - JSON question-answer endpoint
- `GET /docs` - interactive OpenAPI documentation

## API Example

Request:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is Linux?","top_k":4}'
```

Example response:

```json
{
  "answer": "Linux is an operating system ... [linux-notes.pdf, page 2].",
  "sources": [
    {
      "document": "linux-notes.pdf",
      "page": 2,
      "confidence": 0.47
    }
  ],
  "confidence": 0.47
}
```

Confidence values are derived from FAISS similarity distances. They are useful as relative retrieval signals, not calibrated probabilities of correctness.

## Grounding Behavior

The prompt instructs the model to:

1. Use only supplied document context.
2. Keep answers concise and factual.
3. Attach document and page citations.
4. Return the exact fallback sentence when the evidence is insufficient.

The LLM does not browse Wikipedia or use external knowledge tools. This preserves the enterprise-document-only trust boundary required by the assignment.

## Testing

```bash
python -m pytest tests -q
python -m compileall -q app.py api.py ingest.py rag.py utils tests
```

Current result: `46 passed`.

Tests use fakes and dependency injection for external services, so they do not require a Groq API call.

## Logging and Error Handling

Python logging records PDF loading, chunk creation, embedding generation, retrieval, index persistence, provider calls, and failures. `LOG_LEVEL` controls verbosity.

Expected errors are converted into clear UI messages or HTTP status codes:

| Condition | Behavior |
| --- | --- |
| Empty question | Validation error |
| No valid PDFs | Ingestion error |
| Corrupted PDF | Logged and skipped; ingestion continues when other PDFs are valid |
| Missing/incomplete FAISS index | Retrieval error with rebuild guidance |
| Missing Groq key | Explicit configuration error |
| Groq timeout or provider failure | Bounded retry followed by LLM error |

## Screenshots

The following paths are reserved for submission screenshots:

| View | Placeholder path |
| --- | --- |
| Streamlit chat with citations | `architecture/screenshots/streamlit-chat.png` |
| FastAPI Swagger documentation | `architecture/screenshots/fastapi-docs.png` |
| Successful `/ask` response | `architecture/screenshots/api-response.png` |

## Production Notes

- Run Streamlit and FastAPI behind HTTPS and an authenticated reverse proxy.
- Store secrets in a managed secret store instead of a checked-in file.
- Treat FAISS files as trusted application artifacts because local loading deserializes metadata.
- Keep tenant indexes isolated when supporting multiple organizations.
- Add request IDs, centralized logs, metrics, tracing, rate limiting, and provider monitoring before broad deployment.
- Build indexes in a controlled job rather than inside a web request for large document collections.

## Current Limitations

- Conversation history is retained in the Streamlit session but is not injected into retrieval or generation.
- Retrieval is semantic-only; hybrid keyword search and reranking are not implemented.
- Uploaded documents and indexes are local to one application instance.
- The API has no built-in authentication or tenant authorization.
- Feedback is stored only in the active Streamlit session.

## Future Improvements

- Add BM25 plus vector hybrid retrieval
- Add cross-encoder reranking and query rewriting
- Add persistent conversation memory with explicit context controls
- Add OCR for scanned PDFs and support for DOCX, HTML, and spreadsheets
- Add SSO/OIDC, role-based access, audit logs, and tenant isolation
- Persist feedback and build retrieval-quality evaluation datasets
- Add asynchronous ingestion, object storage, and managed vector-database support
- Add containerization, CI, observability, and deployment manifests

## License

Add the organization-approved license before distribution.
