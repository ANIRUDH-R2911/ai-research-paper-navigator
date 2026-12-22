import pytest
from langchain_core.embeddings import Embeddings

from src.embeddings import DocumentEmbedder


class FakeEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.document_inputs: list[str] = []
        self.query_inputs: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_inputs.extend(texts)
        return [[1.0] + [0.0] * (self.dimensions - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return [1.0] + [0.0] * (self.dimensions - 1)


def test_embedder_initializes_without_loading_model():
    embedder = DocumentEmbedder()
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimensions == 384
    assert embedder.device == "cpu"
    assert embedder._embeddings is None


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
    assert fake.query_inputs == ["Represent this sentence for searching relevant passages: What is attention?"]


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


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match="device"):
        DocumentEmbedder(device="  ")
