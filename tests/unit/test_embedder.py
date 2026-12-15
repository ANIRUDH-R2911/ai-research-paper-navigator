from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings

from src.embeddings import DocumentEmbedder, EmbeddedChunk
from src.schemas.chunk import DocumentChunk


class FakeEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.document_inputs: list[str] = []
        self.query_inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_inputs.extend(texts)
        return [
            [1.0] + [0.0] * (self.dimensions - 1)
            for _ in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return [1.0] + [0.0] * (self.dimensions - 1)


def create_chunk(content: str = "Attention improves representation learning.") -> DocumentChunk:
    return DocumentChunk(
        paper_id=uuid4(),
        chunk_index=0,
        content=content,
        page_number=1,
        source_metadata={
            "file_name": "test_paper.pdf",
            "source_provider": "arxiv",
        },
    )

def test_embedder_initializes_without_loading_model():
    embedder = DocumentEmbedder()
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimensions == 384
    assert embedder.device == "cpu"
    assert embedder._embeddings is None

def test_embed_chunks_returns_embedded_chunks():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    chunk = create_chunk()
    results = embedder.embed_chunks([chunk])
    assert len(results) == 1
    assert isinstance(results[0], EmbeddedChunk)
    assert results[0].chunk == chunk
    assert len(results[0].embedding) == 384
    assert results[0].model_name == embedder.model_name
    assert results[0].dimensions == 384

def test_embed_chunks_preserves_chunk_metadata():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    chunk = create_chunk()
    result = embedder.embed_chunks([chunk])[0]
    assert result.chunk.paper_id == chunk.paper_id
    assert result.chunk.page_number == chunk.page_number
    assert result.chunk.source_metadata == chunk.source_metadata

def test_embed_multiple_chunks_in_one_batch():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    chunks = [
        create_chunk("First research passage."),
        create_chunk("Second research passage."),
        create_chunk("Third research passage."),
    ]
    results = embedder.embed_chunks(chunks)
    assert len(results) == 3
    assert len(fake.document_inputs) == 3
    assert fake.document_inputs == [chunk.content for chunk in chunks]

def test_empty_chunk_list_returns_empty_list():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    assert embedder.embed_chunks([]) == []
    assert fake.document_inputs == []

def test_non_document_chunk_input_is_rejected():
    embedder = DocumentEmbedder(embeddings=FakeEmbeddings())
    with pytest.raises(TypeError, match="DocumentChunk"):
        embedder.embed_chunks(["invalid input"])

def test_query_embedding_returns_correct_dimensions():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    vector = embedder.embed_query("What is attention?")
    assert len(vector) == 384
    assert vector[0] == 1.0

def test_query_instruction_is_applied():
    fake = FakeEmbeddings()
    embedder = DocumentEmbedder(embeddings=fake)
    embedder.embed_query("What is attention?")
    assert fake.query_inputs == [
        "Represent this sentence for searching relevant passages: "
        "What is attention?"
    ]

def test_empty_query_is_rejected():
    embedder = DocumentEmbedder(embeddings=FakeEmbeddings())
    with pytest.raises(ValueError, match="cannot be empty"):
        embedder.embed_query("   ")

def test_non_string_query_is_rejected():
    embedder = DocumentEmbedder(embeddings=FakeEmbeddings())
    with pytest.raises(TypeError, match="string"):
        embedder.embed_query(123)

def test_invalid_model_dimensions_are_rejected():
    with pytest.raises(ValueError, match="dimensions"):
        DocumentEmbedder(dimensions=0)

def test_empty_model_name_is_rejected():
    with pytest.raises(ValueError, match="model_name"):
        DocumentEmbedder(model_name="  ")

def test_invalid_vector_dimensions_are_rejected():
    fake = FakeEmbeddings(dimensions=128)
    embedder = DocumentEmbedder(embeddings=fake)
    with pytest.raises(ValueError, match="Expected 384"):
        embedder.embed_chunks([create_chunk()])

def test_non_finite_embedding_values_are_rejected():
    class InvalidEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[float("nan")] + [0.0] * 383 for _ in texts]

    embedder = DocumentEmbedder(embeddings=InvalidEmbeddings())
    with pytest.raises(ValueError, match="non-finite"):
        embedder.embed_chunks([create_chunk()])

def test_wrong_number_of_vectors_is_rejected():
    class IncompleteEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return []

    embedder = DocumentEmbedder(embeddings=IncompleteEmbeddings())
    with pytest.raises(ValueError, match="different number"):
        embedder.embed_chunks([create_chunk()])

def test_embedded_chunk_rejects_dimension_mismatch():
    chunk = create_chunk()
    with pytest.raises(ValueError, match="dimensions"):
        EmbeddedChunk(
            chunk=chunk,
            embedding=[0.1, 0.2],
            model_name="test-model",
            dimensions=384,
        )

def test_embedded_chunk_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite"):
        EmbeddedChunk(
            chunk=create_chunk(),
            embedding=[float("inf")],
            model_name="test-model",
            dimensions=1,
        )

def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match="device"):
        DocumentEmbedder(device="  ")