import json
from uuid import UUID

from langchain_core.documents import Document

from src.schemas.chunk import DocumentChunk
from src.schemas.evidence import Evidence


class ContextBuilder:
    """Converts retrieved documents into structured evidence and LLM context."""

    def build(
        self,
        retrieved_documents: list[tuple[Document, float]],
        retrieval_method: str = "semantic",
    ) -> tuple[str, list[Evidence]]:
        if not retrieval_documents_valid(retrieved_documents):
            raise TypeError("Retrieved results must contain Document and score pairs.")

        if not retrieval_method.strip():
            raise ValueError("retrieval_method cannot be empty.")

        evidence_items: list[Evidence] = []

        for rank, (document, score) in enumerate(retrieved_documents, start=1):
            metadata = document.metadata
            source_metadata_json = metadata.get("source_metadata_json", "{}")
            try:
                source_metadata = json.loads(source_metadata_json)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Retrieved document contains invalid source_metadata_json.") from exc

            if not isinstance(source_metadata, dict):
                raise ValueError("source_metadata_json must contain a JSON object.")

            page_number = int(metadata["page_number"])
            section = metadata.get("section") or None
            chunk = DocumentChunk(
                chunk_id=UUID(metadata["source_chunk_id"]),
                paper_id=UUID(metadata["paper_id"]),
                chunk_index=int(metadata["chunk_index"]),
                content=document.page_content,
                page_number=page_number if page_number > 0 else None,
                section=section,
                source_metadata=source_metadata,
            )
            evidence_items.append(
                Evidence(
                    source_label=f"[S{rank}]",
                    chunk=chunk,
                    retrieval_rank=rank,
                    retrieval_score=float(score),
                    retrieval_method=retrieval_method,
                )
            )

        context = self.format_context(evidence_items)
        return context, evidence_items

    @staticmethod
    def format_context(evidence_items: list[Evidence]) -> str:
        sections: list[str] = []
        for evidence in evidence_items:
            chunk = evidence.chunk
            source_details = [evidence.source_label]
            if chunk.page_number is not None:
                source_details.append(f"Page: {chunk.page_number}")

            if chunk.section:
                source_details.append(f"Section: {chunk.section}")

            sections.append(f"{' | '.join(source_details)}\n{chunk.content}")

        return "\n\n".join(sections)


def retrieval_documents_valid(retrieved_documents: list[tuple[Document, float]]) -> bool:
    if not isinstance(retrieved_documents, list):
        return False

    return all(
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], Document)
        and isinstance(result[1], (int, float))
        and not isinstance(result[1], bool)
        for result in retrieved_documents
    )
