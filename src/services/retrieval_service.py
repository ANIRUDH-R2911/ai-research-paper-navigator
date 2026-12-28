from uuid import UUID

from langchain_core.documents import Document

from src.database.chroma_store import ChromaVectorStore
from src.embeddings.embedder import DocumentEmbedder


class RetrievalService:
    """Coordinates query embedding and vector retrieval."""

    def __init__(self, embedder: DocumentEmbedder | None = None, vector_store: ChromaVectorStore | None = None) -> None:
        self.embedder = embedder if embedder is not None else DocumentEmbedder()
        self.vector_store = vector_store if vector_store is not None else ChromaVectorStore()

    def retrieve(self, query: str, top_k: int = 5, paper_id: UUID | None = None) -> list[tuple[Document, float]]:
        query_embedding = self.embedder.embed_query(query)
        return self.vector_store.search(query_embedding=query_embedding, top_k=top_k, paper_id=paper_id)
