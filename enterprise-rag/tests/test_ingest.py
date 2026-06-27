from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ingest import IngestionError, IngestionPipeline


class FakeLoader:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def load(self) -> list[Document]:
        return self.documents


class FakeChunker:
    def __init__(self, chunks: list[Document]) -> None:
        self.chunks = chunks

    def split(self, documents: list[Document]) -> list[Document]:
        return self.chunks


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeEmbeddingProvider:
    @property
    def embeddings(self) -> Embeddings:
        return FakeEmbeddings()


class FakeVectorStore:
    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents

    def save_local(self, folder_path: str) -> None:
        path = Path(folder_path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "index.faiss").write_text("fake-index", encoding="utf-8")
        (path / "index.pkl").write_text(str(len(self.documents)), encoding="utf-8")


def fake_vectorstore_factory(
    documents: list[Document],
    embeddings: Embeddings,
) -> FakeVectorStore:
    assert embeddings.embed_query("ping") == [1.0, 0.0]
    return FakeVectorStore(documents)


def test_ingestion_pipeline_persists_vectorstore(tmp_path: Path) -> None:
    source_docs = [Document(page_content="Policy", metadata={"document": "a.pdf"})]
    chunks = [Document(page_content="Policy chunk", metadata={"chunk_id": "a:p1:c0"})]
    vectorstore_dir = tmp_path / "vectorstore"
    pipeline = IngestionPipeline(
        loader=FakeLoader(source_docs),
        chunker=FakeChunker(chunks),
        embedding_provider=FakeEmbeddingProvider(),
        vectorstore_dir=vectorstore_dir,
        vectorstore_factory=fake_vectorstore_factory,
    )

    result = pipeline.run()

    assert result.documents_loaded == 1
    assert result.chunks_created == 1
    assert result.vectorstore_dir == vectorstore_dir
    assert (vectorstore_dir / "index.faiss").exists()
    assert (vectorstore_dir / "index.pkl").read_text(encoding="utf-8") == "1"


def test_ingestion_pipeline_rebuilds_existing_vectorstore(tmp_path: Path) -> None:
    source_docs = [Document(page_content="Policy", metadata={})]
    chunks = [Document(page_content="Policy chunk", metadata={})]
    vectorstore_dir = tmp_path / "vectorstore"
    vectorstore_dir.mkdir()
    (vectorstore_dir / "old.index").write_text("stale", encoding="utf-8")
    pipeline = IngestionPipeline(
        loader=FakeLoader(source_docs),
        chunker=FakeChunker(chunks),
        embedding_provider=FakeEmbeddingProvider(),
        vectorstore_dir=vectorstore_dir,
        vectorstore_factory=fake_vectorstore_factory,
    )

    pipeline.run(rebuild=True)

    assert not (vectorstore_dir / "old.index").exists()
    assert (vectorstore_dir / "index.faiss").exists()


def test_ingestion_pipeline_rejects_empty_documents(tmp_path: Path) -> None:
    pipeline = IngestionPipeline(
        loader=FakeLoader([]),
        chunker=FakeChunker([]),
        embedding_provider=FakeEmbeddingProvider(),
        vectorstore_dir=tmp_path / "vectorstore",
        vectorstore_factory=fake_vectorstore_factory,
    )

    with pytest.raises(IngestionError, match="No documents"):
        pipeline.run()


def test_ingestion_pipeline_wraps_vectorstore_failures(tmp_path: Path) -> None:
    def failing_factory(
        documents: list[Document],
        embeddings: Embeddings,
    ) -> FakeVectorStore:
        raise RuntimeError("boom")

    pipeline = IngestionPipeline(
        loader=FakeLoader([Document(page_content="Policy", metadata={})]),
        chunker=FakeChunker([Document(page_content="Policy chunk", metadata={})]),
        embedding_provider=FakeEmbeddingProvider(),
        vectorstore_dir=tmp_path / "vectorstore",
        vectorstore_factory=failing_factory,
    )

    with pytest.raises(IngestionError, match="Failed to create or save"):
        pipeline.run()
