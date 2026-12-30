import math
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings

from src.embeddings import DocumentEmbedder, EmbeddingReadyDocument


class FakeEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 4):
        self.dimensions = dimensions
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(texts)
        return [[1.0 / math.sqrt(self.dimensions)] * self.dimensions for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [1.0 / math.sqrt(self.dimensions)] * self.dimensions


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()


@pytest.fixture
def embedder(fake_embeddings):
    return DocumentEmbedder(dimensions=4, embeddings=fake_embeddings)


@pytest.fixture
def prepared_document():
    return EmbeddingReadyDocument(
        source_chunk_id=uuid4(),
        paper_id=uuid4(),
        chunk_index=0,
        content="Transformer attention mechanism.",
        page_number=3,
        section="3 Model Architecture",
        source_metadata={"chunk_type": "text"},
        token_count=10,
    )


def test_embed_prepared_document(embedder, prepared_document):
    result = embedder.embed_prepared_documents([prepared_document])
    assert len(result) == 1
    assert result[0].document == prepared_document
    assert len(result[0].embedding) == 4
    assert result[0].model_name == "BAAI/bge-small-en-v1.5"
    assert result[0].dimensions == 4


def test_embedding_preserves_preparation_metadata(embedder, prepared_document):
    result = embedder.embed_prepared_documents([prepared_document])[0]
    assert result.document.source_chunk_id == prepared_document.source_chunk_id
    assert result.document.paper_id == prepared_document.paper_id
    assert result.document.page_number == 3
    assert result.document.section == "3 Model Architecture"
    assert result.document.source_metadata == {"chunk_type": "text"}


def test_multiple_prepared_documents_are_embedded(embedder, fake_embeddings, prepared_document):
    second = prepared_document.model_copy(update={"content": "Self attention computes contextual representations."})
    result = embedder.embed_prepared_documents([prepared_document, second])
    assert len(result) == 2
    assert len(fake_embeddings.document_calls[-1]) == 2


def test_empty_prepared_documents_return_empty_list(embedder, fake_embeddings):
    assert embedder.embed_prepared_documents([]) == []
    assert fake_embeddings.document_calls == []


def test_invalid_prepared_document_type_is_rejected(embedder):
    with pytest.raises(TypeError, match="EmbeddingReadyDocument"):
        embedder.embed_prepared_documents(["invalid"])


def test_embedding_dimension_mismatch_is_rejected(fake_embeddings):
    embedder = DocumentEmbedder(dimensions=5, embeddings=fake_embeddings)
    document = EmbeddingReadyDocument(
        source_chunk_id=uuid4(),
        paper_id=uuid4(),
        chunk_index=0,
        content="Test content.",
        token_count=5,
    )
    with pytest.raises(ValueError, match="dimensions"):
        embedder.embed_prepared_documents([document])


def test_non_finite_embedding_is_rejected(prepared_document):
    class InvalidEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts):
            return [[float("nan"), 0.0, 0.0, 0.0] for _ in texts]

    embedder = DocumentEmbedder(dimensions=4, embeddings=InvalidEmbeddings())

    with pytest.raises(ValueError, match="non-finite"):
        embedder.embed_prepared_documents([prepared_document])


def test_query_embedding_still_works(embedder, fake_embeddings):
    result = embedder.embed_query("How does attention work?")
    assert len(result) == 4
    assert fake_embeddings.query_calls == ["Represent this sentence for searching relevant passages: How does attention work?"]


def test_query_rejects_empty_input(embedder):
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_query("   ")


def test_wrong_number_of_vectors_is_rejected(prepared_document):
    class IncompleteEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return []

    embedder = DocumentEmbedder(embeddings=IncompleteEmbeddings())
    with pytest.raises(ValueError, match="different number"):
        embedder.embed_prepared_documents([prepared_document])
