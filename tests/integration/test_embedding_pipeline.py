import math
import os
from uuid import uuid4

import pytest
from langchain_core.embeddings import Embeddings

from src.database import ChromaVectorStore, VectorRecord
from src.embeddings import DocumentEmbedder, EmbeddingPreparer
from src.schemas.chunk import DocumentChunk


class FakeEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 4):
        self.dimensions = dimensions
        self.query_calls = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [1.0, 0.0, 0.0, 0.0]


@pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION") != "1",
    reason="Set RUN_MODEL_INTEGRATION=1 to run real-model integration tests.",
)
def test_real_embedding_pipeline():
    preparer = EmbeddingPreparer()
    embedder = DocumentEmbedder()
    chunks = [
        DocumentChunk(
            paper_id=uuid4(),
            chunk_index=0,
            content=("Transformer attention mechanisms allow models to focus on relevant information in a sequence."),
            page_number=1,
            source_metadata={"source_provider": "arxiv"},
        ),
        DocumentChunk(
            paper_id=uuid4(),
            chunk_index=1,
            content=("Retrieval augmented generation combines information retrieval with language model generation."),
            page_number=2,
            source_metadata={"source_provider": "openalex"},
        ),
    ]
    prepared_documents = preparer.prepare_chunks(chunks)
    embedded_documents = embedder.embed_prepared_documents(prepared_documents)
    query_vector = embedder.embed_query("How do transformer attention mechanisms work?")
    assert len(embedded_documents) == 2
    assert len(query_vector) == 384

    for prepared, embedded in zip(prepared_documents, embedded_documents, strict=True):
        assert embedded.document == prepared
        assert embedded.model_name == "BAAI/bge-small-en-v1.5"
        assert embedded.dimensions == 384
        assert len(embedded.embedding) == 384
        assert all(math.isfinite(value) for value in embedded.embedding)
        vector_norm = math.sqrt(sum(value**2 for value in embedded.embedding))
        assert vector_norm == pytest.approx(1.0, abs=1e-5)

    query_norm = math.sqrt(sum(value**2 for value in query_vector))
    assert query_norm == pytest.approx(1.0, abs=1e-5)


def test_query_embedding_and_chroma_retrieval(tmp_path):
    fake_embeddings = FakeEmbeddings()
    embedder = DocumentEmbedder(dimensions=4, embeddings=fake_embeddings)
    query = "How do transformer attention mechanisms work?"
    query_vector = embedder.embed_query(query)
    paper_id = uuid4()
    record = VectorRecord(
        embedding_id=uuid4(),
        source_chunk_id=uuid4(),
        paper_id=paper_id,
        chunk_index=0,
        content="Transformer attention mechanisms help models focus on relevant tokens.",
        embedding=[1.0, 0.0, 0.0, 0.0],
        model_name="BAAI/bge-small-en-v1.5",
        dimensions=4,
        page_number=2,
        section="Introduction",
        transformation_type="none",
        group_index=0,
        group_count=1,
        token_count=12,
        source_metadata_json='{"chunk_type": "text"}',
    )

    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_integration")
    store.upsert([record])
    results = store.search(query_embedding=query_vector, top_k=1)
    assert len(results) == 1
    document, distance = results[0]
    assert document.id == str(record.embedding_id)
    assert document.page_content == record.content
    assert document.metadata["paper_id"] == str(paper_id)
    assert document.metadata["source_chunk_id"] == str(record.source_chunk_id)
    assert document.metadata["section"] == "Introduction"
    assert distance == pytest.approx(0.0, abs=1e-5)
    assert fake_embeddings.query_calls == [
        "Represent this sentence for searching relevant passages: How do transformer attention mechanisms work?"
    ]
