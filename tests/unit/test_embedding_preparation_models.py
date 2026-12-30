from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.embeddings.preparation_models import EmbeddingReadyDocument
from src.schemas.chunk import DocumentChunk


@pytest.fixture
def original_chunk():
    return DocumentChunk(
        paper_id=uuid4(),
        chunk_index=46,
        content="Original research table content.",
        page_number=8,
        section="3 Model Architecture",
        source_metadata={
            "chunk_type": "table",
            "element_ids": ["#/tables/1"],
            "element_types": ["table"],
            "page_numbers": [8],
            "elements": [
                {
                    "element_id": "#/tables/1",
                    "element_type": "table",
                    "page_number": 8,
                    "section_path": ["3 Model Architecture"],
                }
            ],
        },
    )


def test_embedding_ready_document_preserves_provenance(original_chunk):
    prepared = EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content=original_chunk.content,
        page_number=original_chunk.page_number,
        section=original_chunk.section,
        source_metadata=original_chunk.source_metadata,
        token_count=25,
    )
    assert prepared.source_chunk_id == original_chunk.chunk_id
    assert prepared.paper_id == original_chunk.paper_id
    assert prepared.chunk_index == original_chunk.chunk_index
    assert prepared.page_number == 8
    assert prepared.section == "3 Model Architecture"
    assert prepared.source_metadata == original_chunk.source_metadata
    assert prepared.source_metadata["element_ids"] == ["#/tables/1"]


def test_embedding_ready_document_generates_unique_ids(original_chunk):
    first = EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content="Prepared content one.",
        token_count=10,
    )
    second = EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content="Prepared content two.",
        token_count=10,
    )
    assert first.embedding_id != second.embedding_id
    assert first.source_chunk_id == second.source_chunk_id


def test_untransformed_document_uses_default_group_metadata(original_chunk):
    prepared = EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content=original_chunk.content,
        token_count=25,
    )
    assert prepared.transformation_type == "none"
    assert prepared.group_index == 0
    assert prepared.group_count == 1


def test_table_row_group_metadata_is_valid(original_chunk):
    prepared = EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content="Table 2: Results\n| Model | Score |\n| A | 95 |",
        transformation_type="table_row_group",
        group_index=1,
        group_count=3,
        token_count=35,
    )
    assert prepared.transformation_type == "table_row_group"
    assert prepared.group_index == 1
    assert prepared.group_count == 3


def test_group_index_cannot_exceed_group_count(original_chunk):
    with pytest.raises(ValidationError, match="group_index"):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content="Prepared content.",
            transformation_type="table_row_group",
            group_index=3,
            group_count=3,
            token_count=10,
        )


def test_untransformed_document_cannot_have_multiple_groups(original_chunk):
    with pytest.raises(ValidationError, match="Untransformed"):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content="Prepared content.",
            group_index=0,
            group_count=2,
            token_count=10,
        )


@pytest.mark.parametrize("invalid_content", ["", "   "])
def test_empty_content_is_rejected(original_chunk, invalid_content):
    with pytest.raises(ValidationError):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content=invalid_content,
            token_count=10,
        )


@pytest.mark.parametrize("invalid_token_count", [0, -1])
def test_invalid_token_count_is_rejected(original_chunk, invalid_token_count):
    with pytest.raises(ValidationError):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content="Prepared content.",
            token_count=invalid_token_count,
        )


def test_invalid_page_number_is_rejected(original_chunk):
    with pytest.raises(ValidationError):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content="Prepared content.",
            page_number=0,
            token_count=10,
        )


def test_unknown_fields_are_rejected(original_chunk):
    with pytest.raises(ValidationError, match="extra"):
        EmbeddingReadyDocument(
            source_chunk_id=original_chunk.chunk_id,
            paper_id=original_chunk.paper_id,
            chunk_index=original_chunk.chunk_index,
            content="Prepared content.",
            token_count=10,
            unknown_field="unexpected",
        )


def test_original_chunk_remains_unchanged(original_chunk):
    original_content = original_chunk.content
    original_metadata = original_chunk.source_metadata.copy()
    EmbeddingReadyDocument(
        source_chunk_id=original_chunk.chunk_id,
        paper_id=original_chunk.paper_id,
        chunk_index=original_chunk.chunk_index,
        content="Transformed embedding representation.",
        page_number=original_chunk.page_number,
        section=original_chunk.section,
        source_metadata=original_chunk.source_metadata,
        transformation_type="table_row_group",
        group_index=0,
        group_count=2,
        token_count=20,
    )
    assert original_chunk.content == original_content
    assert original_chunk.source_metadata == original_metadata
