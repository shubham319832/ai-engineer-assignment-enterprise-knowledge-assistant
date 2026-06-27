# Enterprise Knowledge Assistant Architecture

## System Context

The application has two entry points over one shared RAG service. Streamlit provides the interactive document and chat workflow, while FastAPI provides a typed HTTP interface for integrations. Both use the same local FAISS index and Groq generation adapter.

```mermaid
flowchart TB
    USER["Knowledge worker"]
    CLIENT["Enterprise API client"]
    UI["Streamlit app"]
    API["FastAPI service"]
    RAG["EnterpriseRAG orchestration"]
    RET["FAISSRetriever"]
    VS[("FAISS index and metadata")]
    EMB["all-MiniLM-L6-v2"]
    GROQ["Groq chat completion API"]

    USER --> UI
    CLIENT --> API
    UI --> RAG
    API --> RAG
    RAG --> RET
    RET --> EMB
    RET --> VS
    RAG --> GROQ
    GROQ --> RAG
    RAG --> UI
    RAG --> API
```

## Ingestion Flow

```mermaid
sequenceDiagram
    actor Operator
    participant Pipeline as IngestionPipeline
    participant Loader as PDFLoader / PyMuPDF
    participant Splitter as RecursiveCharacterTextSplitter
    participant Embeddings as MiniLM Embeddings
    participant FAISS as Local FAISS Store

    Operator->>Pipeline: Run ingest.py --rebuild
    Pipeline->>Loader: Load PDFs from data directory
    loop Each valid PDF page
        Loader-->>Pipeline: Text plus document/page metadata
    end
    Pipeline->>Splitter: Split documents (800 / 150)
    Splitter-->>Pipeline: Metadata-preserving chunks
    Pipeline->>Embeddings: Embed all chunks
    Embeddings-->>Pipeline: Normalized vectors
    Pipeline->>FAISS: Build and save index
    FAISS-->>Operator: index.faiss and index.pkl
```

The overlap preserves context across chunk boundaries, while recursive separators prefer paragraph, line, and word boundaries before character-level splitting. Corrupted files are logged and skipped so one bad PDF does not prevent valid documents from being indexed.

## Question-Answer Flow

```mermaid
sequenceDiagram
    actor User
    participant Entry as Streamlit or FastAPI
    participant RAG as EnterpriseRAG
    participant Retriever as FAISSRetriever
    participant FAISS as FAISS Index
    participant LLM as Groq LLM

    User->>Entry: Submit question and optional top_k
    Entry->>Entry: Validate input
    Entry->>RAG: ask(question, top_k)
    RAG->>Retriever: retrieve(question)
    Retriever->>FAISS: Similarity search
    FAISS-->>Retriever: Ranked chunks and distances
    Retriever-->>RAG: Chunks, metadata, confidence
    RAG->>RAG: Build grounded context and prompt
    RAG->>LLM: System prompt plus retrieved context
    LLM-->>RAG: Concise grounded answer
    RAG->>RAG: Attach deduplicated citations
    RAG-->>Entry: Answer, sources, confidence
    Entry-->>User: Render UI or JSON response
```

## Component Responsibilities

| Component | Responsibility |
| --- | --- |
| `app.py` | Chat session state, uploads, index rebuilds, feedback, and citation rendering |
| `api.py` | Pydantic request/response contracts, HTTP status mapping, and OpenAPI exposure |
| `ingest.py` | Coordinates loading, chunking, embedding, rebuilding, and persistence |
| `rag.py` | Enforces the grounding prompt and assembles answer/source domain models |
| `utils/loader.py` | Extracts page text and preserves source metadata |
| `utils/chunking.py` | Creates overlapping metadata-preserving chunks |
| `utils/embeddings.py` | Lazily initializes local Sentence Transformer embeddings |
| `utils/retriever.py` | Loads FAISS, runs top-K search, and normalizes retrieval confidence |
| `utils/llm.py` | Lazily initializes Groq with bounded timeout and retries |

## Trust Boundaries

```mermaid
flowchart LR
    subgraph Local["Local enterprise boundary"]
        PDF["Enterprise PDFs"]
        PIPE["Ingestion and retrieval"]
        IDX[("FAISS index")]
        UIAPI["Streamlit / FastAPI"]
        PDF --> PIPE --> IDX
        UIAPI --> IDX
    end

    subgraph External["External provider boundary"]
        GROQ["Groq API"]
    end

    UIAPI -->|"Retrieved excerpts and question"| GROQ
    GROQ -->|"Generated answer"| UIAPI
```

Retrieved document excerpts are sent to Groq to generate an answer. Deployments handling sensitive information must confirm provider terms, retention settings, regional requirements, and organizational data-classification policies.

## Scalability Path

The local FAISS design is appropriate for an assignment, workstation, or single-instance deployment. A larger production system can retain the loader, chunker, retriever, and LLM interfaces while replacing local storage with asynchronous ingestion, object storage, a managed vector database, tenant-scoped indexes, and horizontally scaled API workers.
