from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from src.database.models import VectorRecord, VectorSearchHit


class VectorStore(Protocol):
    def upsert(self, records: Sequence[VectorRecord]) -> int:
        """Insert or update vector records."""
        ...

    def delete_by_paper_id(self, paper_id: UUID) -> int:
        """Delete all vector records belonging to a paper."""
        ...

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        paper_id: UUID | None = None,
    ) -> list[VectorSearchHit]:
        """Retrieve the most relevant records."""
        ...

    def get_by_paper_id(self, paper_id: UUID) -> list[VectorRecord]:
        """Retrieve all stored records belonging to a paper."""
        ...

    def count(self) -> int:
        """Return the total number of stored records."""
        ...

    def delete_by_ids(self, record_ids: Sequence[str]) -> int:
        """Delete records using their storage IDs."""
        ...
