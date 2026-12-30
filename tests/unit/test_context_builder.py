import json
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from src.retrieval.context_builder import ContextBuilder


@pytest.fixture
def builder():
    return ContextBuilder()


@pytest.fixture
def retrieved_documents():
    paper_id = uuid4()
    chunk_id = uuid4()
    return [
        (
            Document(
                page_content="Self-attention allows tokens to interact.",
                metadata={
                    "paper_id": str(paper_id),
                    "source_chunk_id": str(chunk_id),
                    "chunk_index": 12,
                    "page_number": 3,
                    "section": "Introduction",
                    "source_metadata_json": json.dumps({"document_title": "Attention Is All You Need"}),
                },
            ),
            0.92,
        ),
        (
            Document(
                page_content="Multi-head attention uses multiple projections.",
                metadata={
                    "paper_id": str(paper_id),
                    "source_chunk_id": str(uuid4()),
                    "chunk_index": 13,
                    "page_number": 4,
                    "section": "Model Architecture",
                    "source_metadata_json": "{}",
                },
            ),
            0.85,
        ),
    ]


def test_build_returns_context_and_evidence(builder, retrieved_documents):
    context, evidence = builder.build(retrieved_documents)
    assert isinstance(context, str)
    assert len(evidence) == 2
    assert "[S1]" in context
    assert "[S2]" in context


def test_build_assigns_sequential_source_labels(builder, retrieved_documents):
    _, evidence = builder.build(retrieved_documents)
    assert [item.source_label for item in evidence] == ["[S1]", "[S2]"]


def test_build_preserves_retrieval_information(builder, retrieved_documents):
    _, evidence = builder.build(retrieved_documents)
    assert evidence[0].retrieval_rank == 1
    assert evidence[0].retrieval_score == 0.92
    assert evidence[0].retrieval_method == "semantic"


def test_build_preserves_original_chunk_provenance(builder, retrieved_documents):
    _, evidence = builder.build(retrieved_documents)
    first = evidence[0].chunk
    assert first.chunk_index == 12
    assert first.page_number == 3
    assert first.section == "Introduction"
    assert first.source_metadata["document_title"] == "Attention Is All You Need"


def test_build_preserves_paper_and_chunk_ids(builder, retrieved_documents):
    original_metadata = retrieved_documents[0][0].metadata
    _, evidence = builder.build(retrieved_documents)
    assert str(evidence[0].chunk.paper_id) == original_metadata["paper_id"]
    assert str(evidence[0].chunk.chunk_id) == original_metadata["source_chunk_id"]


def test_build_uses_retrieved_content(builder, retrieved_documents):
    _, evidence = builder.build(retrieved_documents)
    assert evidence[0].chunk.content == retrieved_documents[0][0].page_content


def test_build_supports_custom_retrieval_method(builder, retrieved_documents):
    _, evidence = builder.build(retrieved_documents, retrieval_method="hybrid")
    assert all(item.retrieval_method == "hybrid" for item in evidence)


def test_build_returns_empty_results_for_empty_retrieval(builder):
    context, evidence = builder.build([])
    assert context == ""
    assert evidence == []


def test_build_formats_page_and_section_information(builder, retrieved_documents):
    context, _ = builder.build(retrieved_documents)
    assert "[S1] | Page: 3 | Section: Introduction" in context
    assert "[S2] | Page: 4 | Section: Model Architecture" in context


def test_build_rejects_invalid_retrieval_method(builder, retrieved_documents):
    with pytest.raises(ValueError, match="retrieval_method"):
        builder.build(retrieved_documents, retrieval_method=" ")


def test_build_rejects_invalid_result_structure(builder):
    with pytest.raises(TypeError):
        builder.build([("not a document", 0.9)])


def test_build_rejects_invalid_source_metadata_json(builder):
    document = Document(
        page_content="Example content",
        metadata={
            "paper_id": str(uuid4()),
            "source_chunk_id": str(uuid4()),
            "chunk_index": 0,
            "page_number": 0,
            "section": "",
            "source_metadata_json": "invalid json",
        },
    )
    with pytest.raises(ValueError, match="invalid source_metadata_json"):
        builder.build([(document, 0.9)])
