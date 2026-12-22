import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import chromadb

from src.database.models import VectorRecord, VectorSearchHit
from src.database.vector_store import VectorStore


class VectorStoreError(RuntimeError):
    """Raised when a vector database operation fails."""


class ChromaVectorStore(VectorStore):
    COLLECTION_NAME = "research_paper_chunks"
    DISTANCE_METRIC = "cosine"

    def __init__(self, persist_directory: str | Path | None = None, collection_name: str = COLLECTION_NAME) -> None:
        if persist_directory is None:
            persist_directory = Path(__file__).resolve().parents[2] / "data" / "chroma_db"

        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=None,
                metadata={"hnsw:space": self.DISTANCE_METRIC},
            )
            collection_metadata = self._collection.metadata or {}
            configured_metric = collection_metadata.get("hnsw:space")
            if configured_metric != self.DISTANCE_METRIC:
                raise VectorStoreError(
                    f"Existing collection uses distance metric {configured_metric!r}; expected {self.DISTANCE_METRIC!r}."
                )

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("Failed to initialize persistent ChromaDB storage.") from exc

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        if not records:
            return 0

        dimensions = {record.dimensions for record in records}
        if len(dimensions) != 1:
            raise ValueError("All records in one upsert operation must have the same embedding dimensions.")

        try:
            self._collection.upsert(
                ids=[record.record_id for record in records],
                embeddings=[record.embedding for record in records],
                documents=[record.content for record in records],
                metadatas=[record.to_metadata() for record in records],
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert {len(records)} vector records.") from exc

        return len(records)

    def delete_by_paper_id(self, paper_id: UUID) -> int:
        try:
            existing = self._collection.get(
                where={"paper_id": str(paper_id)},
                include=["metadatas"],
            )
            record_ids = existing["ids"]
            if not record_ids:
                return 0

            self._collection.delete(ids=record_ids)
            return len(record_ids)

        except Exception as exc:
            raise VectorStoreError(f"Failed to delete records for paper {paper_id}.") from exc

    def search(self, query_embedding: list[float], top_k: int = 5, paper_id: UUID | None = None) -> list[VectorSearchHit]:
        if not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in query_embedding
        ):
            raise ValueError("Query embedding must contain finite numbers.")

        if self.count() == 0:
            return []

        where = {"paper_id": str(paper_id)} if paper_id else None
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                include=[
                    "documents",
                    "metadatas",
                    "embeddings",
                    "distances",
                ],
            )
        except Exception as exc:
            raise VectorStoreError("Vector similarity search failed.") from exc

        hits: list[VectorSearchHit] = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        embeddings = results["embeddings"][0]
        distances = results["distances"][0]

        for record_id, content, metadata, embedding, distance in zip(
            ids,
            documents,
            metadatas,
            embeddings,
            distances,
            strict=True,
        ):
            record = self.build_record(record_id=record_id, content=content, metadata=metadata, embedding=embedding)
            hits.append(VectorSearchHit(record=record, distance=float(distance)))

        return hits

    def get_by_paper_id(self, paper_id: UUID) -> list[VectorRecord]:
        try:
            results = self._collection.get(
                where={"paper_id": str(paper_id)},
                include=["documents", "metadatas", "embeddings"],
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to retrieve records for paper {paper_id}.") from exc

        records = [
            self.build_record(
                record_id=record_id,
                content=content,
                metadata=metadata,
                embedding=embedding,
            )
            for record_id, content, metadata, embedding in zip(
                results["ids"],
                results["documents"],
                results["metadatas"],
                results["embeddings"],
                strict=True,
            )
        ]
        return sorted(
            records,
            key=lambda record: (
                record.page_number or 0,
                record.group_index,
                record.record_id,
            ),
        )

    def count(self) -> int:
        try:
            return self._collection.count()
        except Exception as exc:
            raise VectorStoreError("Failed to count stored vector records.") from exc

    @staticmethod
    def build_record(
        record_id: str,
        content: str,
        metadata: dict[str, Any],
        embedding: Sequence[float],
    ) -> VectorRecord:
        """Reconstruct a validated VectorRecord from ChromaDB data."""

        page_number = metadata["page_number"]
        return VectorRecord(
            embedding_id=UUID(record_id),
            source_chunk_id=UUID(metadata["source_chunk_id"]),
            paper_id=UUID(metadata["paper_id"]),
            content=content,
            embedding=[float(value) for value in embedding],
            model_name=metadata["model_name"],
            dimensions=int(metadata["dimensions"]),
            page_number=int(page_number) if page_number else None,
            section=metadata["section"] or None,
            transformation_type=metadata["transformation_type"],
            group_index=int(metadata["group_index"]),
            group_count=int(metadata["group_count"]),
            token_count=int(metadata["token_count"]),
            source_metadata_json=metadata["source_metadata_json"],
        )

    def delete_by_ids(self, record_ids: Sequence[str]) -> int:
        if not record_ids:
            return 0
        try:
            existing = self._collection.get(ids=list(record_ids), include=[])
            existing_ids = existing["ids"]
            if not existing_ids:
                return 0
            self._collection.delete(ids=existing_ids)
            return len(existing_ids)
        except Exception as exc:
            raise VectorStoreError("Failed to delete vector records by ID.") from exc
