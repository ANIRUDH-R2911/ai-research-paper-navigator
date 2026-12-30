from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from src.schemas.chunk import DocumentChunk
from src.schemas.evidence import Evidence


def create_sample_chunk():
    return DocumentChunk(
        paper_id=uuid4(),
        chunk_index=0,
        content="Attention mechanisms help models focus on relevant information.",
        page_number=2,
        section="Introduction",
    )


def test_create_valid_evidence():
    chunk = create_sample_chunk()
    evidence = Evidence(
        chunk=chunk,
        source_label="[S1]",
        retrieval_rank=1,
        retrieval_score=0.92,
        retrieval_method="semantic",
    )
    assert evidence.chunk == chunk
    assert evidence.source_label == "[S1]"
    assert evidence.retrieval_rank == 1
    assert evidence.retrieval_score == 0.92
    assert evidence.retrieval_method == "semantic"
    assert isinstance(evidence.evidence_id, UUID)


def test_evidence_id_is_generated_uniquely():
    chunk = create_sample_chunk()
    evidence_one = Evidence(chunk=chunk)
    evidence_two = Evidence(chunk=chunk)
    assert evidence_one.evidence_id != evidence_two.evidence_id


def test_optional_retrieval_fields_default_correctly():
    evidence = Evidence(chunk=create_sample_chunk())
    assert evidence.source_label is None
    assert evidence.retrieval_rank is None
    assert evidence.retrieval_score is None
    assert evidence.retrieval_method is None


def test_invalid_retrieval_rank_is_rejected():
    with pytest.raises(ValidationError):
        Evidence(chunk=create_sample_chunk(), retrieval_rank=0)


def test_negative_retrieval_rank_is_rejected():
    with pytest.raises(ValidationError):
        Evidence(chunk=create_sample_chunk(), retrieval_rank=-1)


def test_invalid_chunk_is_rejected():
    with pytest.raises(ValidationError):
        Evidence(chunk={"content": "Missing required chunk fields"})


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        Evidence(chunk=create_sample_chunk(), unexpected_field="invalid")


def test_original_source_information_is_preserved():
    chunk = create_sample_chunk()
    evidence = Evidence(chunk=chunk)
    assert evidence.chunk.paper_id == chunk.paper_id
    assert evidence.chunk.chunk_id == chunk.chunk_id
    assert evidence.chunk.page_number == 2
    assert evidence.chunk.section == "Introduction"
    assert evidence.chunk.content == chunk.content


def test_negative_retrieval_score_is_allowed():
    evidence = Evidence(chunk=create_sample_chunk(), retrieval_score=-2.5, retrieval_method="keyword")
    assert evidence.retrieval_score == -2.5


def test_assignment_validation():
    evidence = Evidence(chunk=create_sample_chunk(), retrieval_rank=1)
    with pytest.raises(ValidationError):
        evidence.retrieval_rank = 0


def test_evidence_serialization():
    evidence = Evidence(
        chunk=create_sample_chunk(),
        retrieval_rank=1,
        retrieval_method="hybrid",
    )
    serialized = evidence.model_dump()
    assert serialized["retrieval_rank"] == 1
    assert serialized["retrieval_method"] == "hybrid"
    assert serialized["chunk"]["content"] == evidence.chunk.content


def test_empty_source_label_is_rejected():
    with pytest.raises(ValidationError):
        Evidence(chunk=create_sample_chunk(), source_label="")
