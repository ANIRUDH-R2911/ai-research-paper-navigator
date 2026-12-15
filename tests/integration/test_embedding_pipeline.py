import math
import os
from uuid import uuid4

import pytest

from src.embeddings import DocumentEmbedder
from src.schemas.chunk import DocumentChunk


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION") != "1",
    reason="Set RUN_MODEL_INTEGRATION=1 to run real-model integration tests.",
)

def test_real_embedding_pipeline():
    embedder = DocumentEmbedder()
    chunks = [
        DocumentChunk(
            paper_id=uuid4(),
            chunk_index=0,
            content=(
                "Transformer attention mechanisms allow models to focus on relevant information in a sequence."
            ),
            page_number=1,
            source_metadata={"source_provider": "arxiv"},
        ),
        DocumentChunk(
            paper_id=uuid4(),
            chunk_index=1,
            content=(
                "Retrieval augmented generation combines information retrieval with language model generation."
            ),
            page_number=2,
            source_metadata={"source_provider": "openalex"},
        ),
    ]
    embedded_chunks = embedder.embed_chunks(chunks)
    query_vector = embedder.embed_query("How do transformer attention mechanisms work?")
    assert len(embedded_chunks) == 2
    assert len(query_vector) == 384

    for original, embedded in zip(chunks, embedded_chunks):
        assert embedded.chunk == original
        assert embedded.model_name == "BAAI/bge-small-en-v1.5"
        assert embedded.dimensions == 384
        assert len(embedded.embedding) == 384
        assert all(math.isfinite(value) for value in embedded.embedding)
        vector_norm = math.sqrt(sum(value**2 for value in embedded.embedding))
        assert vector_norm == pytest.approx(1.0, abs=1e-5)

    query_norm = math.sqrt(sum(value**2 for value in query_vector))
    assert query_norm == pytest.approx(1.0, abs=1e-5)