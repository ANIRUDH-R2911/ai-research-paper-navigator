import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.database.models import VectorRecord
from src.embeddings.models import EmbeddedDocument
from src.embeddings.preparation_models import EmbeddingReadyDocument


@pytest.fixture
def embedded_document():
    document = EmbeddingReadyDocument(
        source_chunk_id=uuid4(),
        paper_id=uuid4(),
        chunk_index=46,
        content="Multi-head attention allows parallel attention operations.",
        page_number=4,
        section="3.2 Multi-Head Attention",
        source_metadata={
            "chunk_type": "table",
            "element_ids": ["#/tables/1"],
            "elements": [
                {
                    "element_id": "#/tables/1",
                    "page_number": 4,
                    "section_path": ["3 Model Architecture"],
                }
            ],
        },
        token_count=20,
    )
    return EmbeddedDocument(
        document=document,
        embedding=[0.5, 0.5, 0.5, 0.5],
        model_name="BAAI/bge-small-en-v1.5",
        dimensions=4,
    )


def test_vector_record_preserves_embedding_and_provenance(embedded_document):
    record = VectorRecord.from_embedded_document(embedded_document)
    assert record.embedding_id == embedded_document.document.embedding_id
    assert record.source_chunk_id == embedded_document.document.source_chunk_id
    assert record.paper_id == embedded_document.document.paper_id
    assert record.chunk_index == embedded_document.document.chunk_index
    assert record.content == embedded_document.document.content
    assert record.page_number == 4
    assert record.section == "3.2 Multi-Head Attention"
    assert record.model_name == "BAAI/bge-small-en-v1.5"
    assert record.dimensions == 4


def test_record_id_is_stable(embedded_document):
    first = VectorRecord.from_embedded_document(embedded_document)
    second = VectorRecord.from_embedded_document(embedded_document)
    assert first.record_id == second.record_id
    assert first.record_id == str(embedded_document.document.embedding_id)


def test_nested_source_metadata_is_preserved(embedded_document):
    record = VectorRecord.from_embedded_document(embedded_document)
    assert record.source_metadata == embedded_document.document.source_metadata
    assert record.source_metadata["elements"][0]["page_number"] == 4


def test_source_metadata_json_is_valid_json(embedded_document):
    record = VectorRecord.from_embedded_document(embedded_document)
    parsed = json.loads(record.source_metadata_json)
    assert parsed == embedded_document.document.source_metadata


def test_metadata_is_chroma_compatible(embedded_document):
    record = VectorRecord.from_embedded_document(embedded_document)
    metadata = record.to_metadata()
    assert metadata["paper_id"] == str(record.paper_id)
    assert metadata["chunk_index"] == record.chunk_index
    assert metadata["source_chunk_id"] == str(record.source_chunk_id)
    assert metadata["page_number"] == 4
    assert metadata["dimensions"] == 4
    assert isinstance(metadata["source_metadata_json"], str)
    for value in metadata.values():
        assert isinstance(value, (str, int, float, bool, list))


def test_missing_page_number_uses_storage_sentinel(embedded_document):
    embedded_document.document.page_number = None
    record = VectorRecord.from_embedded_document(embedded_document)
    assert record.page_number is None
    assert record.to_metadata()["page_number"] == 0


def test_multiple_table_groups_can_share_source_chunk(embedded_document):
    original = embedded_document.document
    first_document = original.model_copy(
        update={
            "group_index": 0,
            "group_count": 2,
            "transformation_type": "table_row_group",
        }
    )
    second_document = original.model_copy(
        update={
            "embedding_id": uuid4(),
            "group_index": 1,
            "group_count": 2,
            "transformation_type": "table_row_group",
        }
    )
    first = VectorRecord.from_embedded_document(
        EmbeddedDocument(
            document=first_document,
            embedding=embedded_document.embedding,
            model_name=embedded_document.model_name,
            dimensions=embedded_document.dimensions,
        )
    )
    second = VectorRecord.from_embedded_document(
        EmbeddedDocument(
            document=second_document,
            embedding=embedded_document.embedding,
            model_name=embedded_document.model_name,
            dimensions=embedded_document.dimensions,
        )
    )
    assert first.source_chunk_id == second.source_chunk_id
    assert first.record_id != second.record_id
    assert first.chunk_index == original.chunk_index
    assert second.chunk_index == original.chunk_index
    assert first.group_index == 0
    assert second.group_index == 1


def test_invalid_embedding_dimensions_are_rejected(embedded_document):
    with pytest.raises(ValidationError, match="dimensions"):
        VectorRecord(
            embedding_id=uuid4(),
            source_chunk_id=uuid4(),
            paper_id=uuid4(),
            chunk_index=0,
            content="Test content",
            embedding=[0.1, 0.2],
            model_name="test-model",
            dimensions=4,
            transformation_type="none",
            group_index=0,
            group_count=1,
            token_count=5,
        )


def test_non_finite_embedding_values_are_rejected(embedded_document):
    with pytest.raises(ValidationError, match="finite"):
        VectorRecord(
            embedding_id=uuid4(),
            source_chunk_id=uuid4(),
            paper_id=uuid4(),
            chunk_index=0,
            content="Test content",
            embedding=[0.1, float("nan"), 0.3, 0.4],
            model_name="test-model",
            dimensions=4,
            transformation_type="none",
            group_index=0,
            group_count=1,
            token_count=5,
        )


def test_invalid_source_metadata_json_is_rejected():
    with pytest.raises(ValidationError, match="valid JSON"):
        VectorRecord(
            embedding_id=uuid4(),
            source_chunk_id=uuid4(),
            paper_id=uuid4(),
            chunk_index=0,
            content="Test content",
            embedding=[0.1, 0.2],
            model_name="test-model",
            dimensions=2,
            transformation_type="none",
            group_index=0,
            group_count=1,
            token_count=5,
            source_metadata_json="{invalid json",
        )


def test_source_metadata_must_be_json_object():
    with pytest.raises(ValidationError, match="JSON object"):
        VectorRecord(
            embedding_id=uuid4(),
            source_chunk_id=uuid4(),
            paper_id=uuid4(),
            chunk_index=0,
            content="Test content",
            embedding=[0.1, 0.2],
            model_name="test-model",
            dimensions=2,
            transformation_type="none",
            group_index=0,
            group_count=1,
            token_count=5,
            source_metadata_json='["not", "an", "object"]',
        )


def test_invalid_table_group_metadata_is_rejected():
    with pytest.raises(ValidationError, match="group_index"):
        VectorRecord(
            embedding_id=uuid4(),
            source_chunk_id=uuid4(),
            paper_id=uuid4(),
            chunk_index=0,
            content="Test content",
            embedding=[0.1, 0.2],
            model_name="test-model",
            dimensions=2,
            transformation_type="table_row_group",
            group_index=2,
            group_count=2,
            token_count=5,
        )


def test_vector_record_preserves_pdf_sha256(embedded_document):
    pdf_sha256 = "a" * 64
    record = VectorRecord.from_embedded_document(embedded_document, pdf_sha256=pdf_sha256)
    assert record.pdf_sha256 == pdf_sha256
    assert record.to_metadata()["pdf_sha256"] == pdf_sha256


def test_pdf_sha256_is_optional(embedded_document):
    record = VectorRecord.from_embedded_document(embedded_document)
    assert record.pdf_sha256 is None
    assert "pdf_sha256" not in record.to_metadata()


@pytest.mark.parametrize(
    "invalid_hash",
    [
        "invalid-hash",
        "a" * 63,
        "a" * 65,
        "A" * 64,
    ],
)
def test_invalid_pdf_sha256_is_rejected(embedded_document, invalid_hash):
    with pytest.raises(ValidationError, match="pdf_sha256"):
        VectorRecord.from_embedded_document(embedded_document, pdf_sha256=invalid_hash)


def test_vector_record_preserves_original_chunk_index(embedded_document):
    embedded_document.document.chunk_index = 46
    record = VectorRecord.from_embedded_document(embedded_document)
    assert record.chunk_index == 46
    assert record.to_metadata()["chunk_index"] == 46
