from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from src.schemas.chunk import DocumentChunk


def test_create_valid_chunk():
    paper_id = uuid4()
    chunk = DocumentChunk(
        paper_id=paper_id,
        chunk_index=0,
        content="Attention mechanisms allow models to focus on relevant information.",
        page_number=2,
        section="Introduction",
    )
    assert chunk.paper_id == paper_id
    assert chunk.chunk_index == 0
    assert chunk.page_number == 2
    assert chunk.section == "Introduction"
    assert isinstance(chunk.chunk_id, UUID)


def test_chunk_id_is_generated_uniquely():
    paper_id = uuid4()
    chunk_one = DocumentChunk(paper_id=paper_id, chunk_index=0, content="First passage.")
    chunk_two = DocumentChunk(paper_id=paper_id, chunk_index=1, content="Second passage.")
    assert chunk_one.chunk_id != chunk_two.chunk_id


def test_optional_fields_default_correctly():
    chunk = DocumentChunk(paper_id=uuid4(), chunk_index=0, content="Example passage.")
    assert chunk.page_number is None
    assert chunk.section is None
    assert chunk.source_metadata == {}


def test_negative_chunk_index_is_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id=uuid4(), chunk_index=-1, content="Example passage.")


def test_zero_page_number_is_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id=uuid4(), chunk_index=0, content="Example passage.", page_number=0)


def test_empty_content_is_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id=uuid4(), chunk_index=0, content="")


def test_whitespace_only_content_is_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id=uuid4(), chunk_index=0, content="   ")


def test_invalid_paper_id_is_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id="not-a-uuid", chunk_index=0, content="Example passage.")


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        DocumentChunk(paper_id=uuid4(), chunk_index=0, content="Example passage.", unexpected_field="invalid")


def test_source_metadata_is_preserved():
    metadata = {"file_name": "attention_paper.pdf", "extraction_method": "pymupdf"}
    chunk = DocumentChunk(paper_id=uuid4(), chunk_index=0, content="Example passage.", source_metadata=metadata)
    assert chunk.source_metadata == metadata


def test_string_whitespace_is_stripped():
    chunk = DocumentChunk(paper_id=uuid4(), chunk_index=0, content="  Example passage.  ", section="  Introduction  ")
    assert chunk.content == "Example passage."
    assert chunk.section == "Introduction"


def test_assignment_validation():
    chunk = DocumentChunk(paper_id=uuid4(), chunk_index=0, content="Example passage.")
    with pytest.raises(ValidationError):
        chunk.chunk_index = -1
