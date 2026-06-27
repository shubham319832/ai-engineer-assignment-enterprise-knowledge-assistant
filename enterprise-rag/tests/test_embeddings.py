import pytest

from utils.embeddings import EmbeddingError, EmbeddingModel


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class FakeEmbeddingModel(EmbeddingModel):
    def _build_embeddings(self) -> FakeEmbeddings:
        return FakeEmbeddings()


def test_embed_documents_filters_empty_texts() -> None:
    model = FakeEmbeddingModel()

    vectors = model.embed_documents(["policy", " ", "security"])

    assert vectors == [[6.0, 1.0], [8.0, 1.0]]


def test_embed_documents_rejects_empty_input() -> None:
    model = FakeEmbeddingModel()

    with pytest.raises(EmbeddingError, match="No non-empty texts"):
        model.embed_documents(["", " "])


def test_embed_query_strips_query_text() -> None:
    model = FakeEmbeddingModel()

    vector = model.embed_query("  access  ")

    assert vector == [6.0, 1.0]


def test_embed_query_rejects_empty_question() -> None:
    model = FakeEmbeddingModel()

    with pytest.raises(EmbeddingError, match="Query cannot be empty"):
        model.embed_query(" ")


def test_embedding_instance_is_lazy_and_cached() -> None:
    model = FakeEmbeddingModel()

    first = model.embeddings
    second = model.embeddings

    assert first is second
