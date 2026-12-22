from uuid import UUID

from src.database.indexing_models import PaperIndexingResult
from src.database.models import VectorRecord
from src.database.vector_store import VectorStore
from src.embeddings.models import EmbeddedDocument


class PaperIndexingService:
    def __init__(self, vector_store: VectorStore) -> None:
        self.vector_store = vector_store

    def index_paper(self, paper_id: UUID, documents: list[EmbeddedDocument]) -> PaperIndexingResult:
        if not documents:
            raise ValueError("Cannot index a paper without embedded documents.")

        if not all(isinstance(document, EmbeddedDocument) for document in documents):
            raise TypeError("All inputs must be EmbeddedDocument instances.")

        if any(document.document.paper_id != paper_id for document in documents):
            raise ValueError("All embedded documents must belong to the specified paper.")

        records = [VectorRecord.from_embedded_document(document) for document in documents]

        incoming_ids = {record.record_id for record in records}
        if len(incoming_ids) != len(records):
            raise ValueError("Duplicate embedding IDs found in indexing input.")

        existing_records = self.vector_store.get_by_paper_id(paper_id)

        existing_ids = {record.record_id for record in existing_records}

        previous_count = len(existing_ids)
        self.vector_store.upsert(records)

        stale_ids = existing_ids - incoming_ids

        deleted_count = self.vector_store.delete_by_ids(list(stale_ids))

        inserted_count = len(incoming_ids - existing_ids)
        updated_count = len(incoming_ids & existing_ids)

        return PaperIndexingResult(
            paper_id=paper_id,
            indexed_count=len(records),
            previous_count=previous_count,
            inserted_count=inserted_count,
            updated_count=updated_count,
            deleted_count=deleted_count,
            total_records=self.vector_store.count(),
        )
