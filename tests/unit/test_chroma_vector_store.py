from uuid import uuid4

import pytest

from src.database.chroma_store import ChromaVectorStore
from src.database.models import VectorRecord


@pytest.fixture
def store(tmp_path):
    return ChromaVectorStore(persist_directory=tmp_path / "chroma_test")


@pytest.fixture
def records():
    paper_id = uuid4()
    first = VectorRecord(
        embedding_id=uuid4(),
        source_chunk_id=uuid4(),
        paper_id=paper_id,
        chunk_index=0,
        content="Attention mechanisms allow models to focus on relevant tokens.",
        embedding=[1.0, 0.0, 0.0, 0.0],
        model_name="test-model",
        dimensions=4,
        page_number=2,
        section="Introduction",
        transformation_type="none",
        group_index=0,
        group_count=1,
        token_count=12,
        source_metadata_json='{"chunk_type": "text"}',
    )

    second = VectorRecord(
        embedding_id=uuid4(),
        source_chunk_id=uuid4(),
        paper_id=paper_id,
        chunk_index=1,
        content="Transformers use self-attention and feed-forward layers.",
        embedding=[0.0, 1.0, 0.0, 0.0],
        model_name="test-model",
        dimensions=4,
        page_number=3,
        section="Architecture",
        transformation_type="none",
        group_index=0,
        group_count=1,
        token_count=10,
        source_metadata_json='{"chunk_type": "text"}',
    )

    third = VectorRecord(
        embedding_id=uuid4(),
        source_chunk_id=uuid4(),
        paper_id=uuid4(),
        chunk_index=2,
        content="Convolutional networks process spatial features.",
        embedding=[0.0, 0.0, 1.0, 0.0],
        model_name="test-model",
        dimensions=4,
        page_number=1,
        section="Background",
        transformation_type="none",
        group_index=0,
        group_count=1,
        token_count=8,
        source_metadata_json='{"chunk_type": "text"}',
    )
    return first, second, third


def test_upsert_inserts_records(store, records):
    assert store.upsert(records) == 3
    assert store.count() == 3


def test_upsert_empty_records_returns_zero(store):
    assert store.upsert([]) == 0
    assert store.count() == 0


def test_upsert_is_idempotent(store, records):
    store.upsert(records)
    store.upsert(records)
    assert store.count() == 3


def test_upsert_updates_existing_record(store, records):
    original = records[0]
    store.upsert([original])
    updated = original.model_copy(update={"content": "Updated attention explanation."})
    store.upsert([updated])
    assert store.count() == 1
    retrieved = store.get_by_paper_id(original.paper_id)
    assert len(retrieved) == 1
    assert retrieved[0].content == "Updated attention explanation."


def test_upsert_rejects_mixed_dimensions(store, records):
    different_dimensions = records[0].model_copy(
        update={
            "embedding_id": uuid4(),
            "dimensions": 3,
            "embedding": [0.1, 0.2, 0.3],
        }
    )
    with pytest.raises(ValueError, match="same embedding dimensions"):
        store.upsert([records[0], different_dimensions])


def test_search_returns_nearest_records(store, records):
    store.upsert(records)
    results = store.search(query_embedding=[1.0, 0.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    document, distance = results[0]
    assert document.id == str(records[0].embedding_id)
    assert document.page_content == records[0].content
    assert distance == pytest.approx(0.0, abs=1e-5)


def test_search_filters_by_paper_id(store, records):
    store.upsert(records)
    results = store.search(query_embedding=[1.0, 0.0, 0.0, 0.0], top_k=5, paper_id=records[0].paper_id)
    assert len(results) == 2
    assert all(document.metadata["paper_id"] == str(records[0].paper_id) for document, _ in results)


def test_search_returns_empty_for_empty_collection(store):
    assert store.search([1.0, 0.0, 0.0, 0.0]) == []


def test_search_rejects_empty_query(store):
    with pytest.raises(ValueError, match="cannot be empty"):
        store.search([])


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_invalid_top_k(store, top_k):
    with pytest.raises(ValueError, match="greater than zero"):
        store.search([1.0, 0.0, 0.0, 0.0], top_k=top_k)


@pytest.mark.parametrize(
    "query",
    [
        [1.0, float("nan"), 0.0, 0.0],
        [1.0, float("inf"), 0.0, 0.0],
    ],
)
def test_search_rejects_non_finite_query(store, query):
    with pytest.raises(ValueError, match="finite"):
        store.search(query)


def test_get_by_paper_id_preserves_provenance(store, records):
    pdf_sha256 = "a" * 64
    first_record = records[0].model_copy(update={"pdf_sha256": pdf_sha256})
    store.upsert([first_record, records[1]])
    retrieved = store.get_by_paper_id(records[0].paper_id)
    assert len(retrieved) == 2

    first = next(item for item in retrieved if item.embedding_id == first_record.embedding_id)
    assert first.source_chunk_id == first_record.source_chunk_id
    assert first.chunk_index == first_record.chunk_index
    assert first.page_number == 2
    assert first.section == "Introduction"
    assert first.source_metadata == {"chunk_type": "text"}
    assert first.embedding == records[0].embedding
    assert first.pdf_sha256 == pdf_sha256


def test_get_by_missing_paper_returns_empty_list(store):
    assert store.get_by_paper_id(uuid4()) == []


def test_delete_by_paper_id(store, records):
    store.upsert(records)
    deleted = store.delete_by_paper_id(records[0].paper_id)
    assert deleted == 2
    assert store.count() == 1
    assert store.get_by_paper_id(records[0].paper_id) == []


def test_delete_missing_paper_returns_zero(store):
    assert store.delete_by_paper_id(uuid4()) == 0


def test_delete_by_ids_deletes_only_selected_records(store, records):
    store.upsert(records)
    deleted = store.delete_by_ids([records[0].record_id])
    assert deleted == 1
    assert store.count() == 2
    remaining = store.get_by_paper_id(records[0].paper_id)
    assert len(remaining) == 1
    assert remaining[0].embedding_id == records[1].embedding_id


def test_delete_by_ids_returns_zero_for_empty_list(store, records):
    store.upsert(records)
    assert store.delete_by_ids([]) == 0
    assert store.count() == 3


def test_delete_by_ids_returns_zero_for_missing_ids(store):
    assert store.delete_by_ids(["nonexistent-record"]) == 0
    assert store.count() == 0


def test_persistence_across_store_instances(tmp_path, records):
    database_path = tmp_path / "persistent_test"
    first_store = ChromaVectorStore(persist_directory=database_path)
    first_store.upsert(records)
    second_store = ChromaVectorStore(persist_directory=database_path)
    assert second_store.count() == 3
    retrieved = second_store.get_by_paper_id(records[0].paper_id)
    assert len(retrieved) == 2


def test_multiple_table_groups_have_distinct_storage_ids(store, records):
    original = records[0]
    second_group = original.model_copy(
        update={
            "embedding_id": uuid4(),
            "group_index": 1,
            "group_count": 2,
            "transformation_type": "table_row_group",
        }
    )
    store.upsert([original, second_group])
    assert store.count() == 2
    assert len(store.get_by_paper_id(original.paper_id)) == 2


def test_search_returns_original_document_metadata(store, records):
    store.upsert([records[0]])
    results = store.search([1.0, 0.0, 0.0, 0.0])
    document, _ = results[0]
    assert document.page_content == records[0].content
    assert document.id == str(records[0].embedding_id)
    assert document.metadata["source_chunk_id"] == str(records[0].source_chunk_id)
    assert document.metadata["chunk_index"] == records[0].chunk_index
    assert document.metadata["model_name"] == records[0].model_name
    assert document.metadata["section"] == records[0].section


def test_get_paper_ids_by_pdf_sha256_returns_matching_paper(store, records):
    pdf_sha256 = "a" * 64
    first = records[0].model_copy(update={"pdf_sha256": pdf_sha256})
    second = records[1].model_copy(update={"pdf_sha256": pdf_sha256})
    store.upsert([first, second])
    paper_ids = store.get_paper_ids_by_pdf_sha256(pdf_sha256)
    assert paper_ids == [records[0].paper_id]


def test_get_paper_ids_by_pdf_sha256_returns_empty_for_no_match(store, records):
    store.upsert(records)
    paper_ids = store.get_paper_ids_by_pdf_sha256("a" * 64)
    assert paper_ids == []


def test_get_paper_ids_by_pdf_sha256_finds_multiple_papers(store, records):
    pdf_sha256 = "b" * 64
    first = records[0].model_copy(update={"pdf_sha256": pdf_sha256})
    second = records[1].model_copy(update={"pdf_sha256": pdf_sha256})
    third = records[2].model_copy(update={"pdf_sha256": pdf_sha256})
    store.upsert([first, second, third])
    paper_ids = store.get_paper_ids_by_pdf_sha256(pdf_sha256)
    assert set(paper_ids) == {
        records[0].paper_id,
        records[2].paper_id,
    }
    assert len(paper_ids) == 2


def test_search_preserves_original_chunk_index(store, records):
    record = records[0].model_copy(update={"chunk_index": 46})
    store.upsert([record])
    results = store.search([1.0, 0.0, 0.0, 0.0])
    document, _ = results[0]
    assert document.metadata["chunk_index"] == 46
