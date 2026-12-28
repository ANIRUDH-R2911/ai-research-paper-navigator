from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from src.database.chroma_store import ChromaVectorStore
from src.embeddings.embedder import DocumentEmbedder
from src.services.retrieval_service import RetrievalService


@pytest.fixture
def embedder():
    return Mock(spec=DocumentEmbedder)


@pytest.fixture
def vector_store():
    return Mock(spec=ChromaVectorStore)


@pytest.fixture
def retrieval_service(embedder, vector_store):
    return RetrievalService(embedder=embedder, vector_store=vector_store)


def test_retrieve_generates_query_embedding(retrieval_service, embedder, vector_store):
    query = "What is the Transformer architecture?"
    embedding = [0.1, 0.2, 0.3]
    embedder.embed_query.return_value = embedding
    vector_store.search.return_value = []
    retrieval_service.retrieve(query)
    embedder.embed_query.assert_called_once_with(query)
    vector_store.search.assert_called_once_with(query_embedding=embedding, top_k=5, paper_id=None)


def test_retrieve_returns_search_results(retrieval_service, embedder, vector_store):
    query = "Explain self-attention."
    embedding = [0.1, 0.2, 0.3]
    expected_results = [
        (
            Document(
                page_content="Self-attention allows tokens to attend to other tokens.",
                metadata={"paper_id": str(uuid4())},
            ),
            0.95,
        )
    ]

    embedder.embed_query.return_value = embedding
    vector_store.search.return_value = expected_results
    results = retrieval_service.retrieve(query)
    assert results == expected_results


def test_retrieve_passes_top_k_to_vector_store(retrieval_service, embedder, vector_store):
    embedder.embed_query.return_value = [0.1, 0.2, 0.3]
    vector_store.search.return_value = []
    retrieval_service.retrieve(query="Explain attention mechanisms.", top_k=3)
    assert vector_store.search.call_args.kwargs["top_k"] == 3


def test_retrieve_filters_by_paper_id(retrieval_service, embedder, vector_store):
    paper_id = uuid4()
    embedder.embed_query.return_value = [0.1, 0.2, 0.3]
    vector_store.search.return_value = []
    retrieval_service.retrieve(query="Explain the methodology.", paper_id=paper_id)
    assert vector_store.search.call_args.kwargs["paper_id"] == paper_id


def test_retrieve_does_not_search_when_embedding_fails(retrieval_service, embedder, vector_store):
    embedder.embed_query.side_effect = ValueError("Invalid query")
    with pytest.raises(ValueError, match="Invalid query"):
        retrieval_service.retrieve("")

    vector_store.search.assert_not_called()
