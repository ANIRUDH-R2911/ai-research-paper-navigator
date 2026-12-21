import math

from langchain_core.embeddings import Embeddings

from src.embeddings.models import EmbeddedChunk, EmbeddedDocument
from src.embeddings.preparation_models import EmbeddingReadyDocument
from src.schemas.chunk import DocumentChunk


class DocumentEmbedder:
    DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    DEFAULT_DIMENSIONS = 384
    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        dimensions: int = DEFAULT_DIMENSIONS,
        device: str = "cpu",
        embeddings: Embeddings | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")

        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero.")

        if not device.strip():
            raise ValueError("device cannot be empty.")

        self.model_name = model_name
        self.dimensions = dimensions
        self.device = device
        self._embeddings = embeddings

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings

                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self.model_name,
                    model_kwargs={"device": self.device},
                    encode_kwargs={"normalize_embeddings": True},
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize embedding model: {self.model_name}") from exc

        return self._embeddings

    def validate_vector(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} embedding dimensions, received {len(vector)}.")

        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding contains non-finite values.")

        return [float(value) for value in vector]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = self.embeddings.embed_documents(texts)
        except Exception as exc:
            raise RuntimeError("Failed to generate document embeddings.") from exc

        if len(vectors) != len(texts):
            raise ValueError("The embedding model returned a different number of vectors than the number of input documents.")

        return [self.validate_vector(vector) for vector in vectors]

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddedChunk]:
        if not chunks:
            return []

        if not all(isinstance(chunk, DocumentChunk) for chunk in chunks):
            raise TypeError("All inputs must be DocumentChunk instances.")

        texts = [chunk.content for chunk in chunks]
        try:
            vectors = self.embeddings.embed_documents(texts)
        except Exception as exc:
            raise RuntimeError("Failed to generate document embeddings.") from exc

        if len(vectors) != len(chunks):
            raise ValueError("The embedding model returned a different number of vectors than the number of input chunks.")

        embedded_chunks = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            validated_vector = self.validate_vector(vector)
            embedded_chunks.append(
                EmbeddedChunk(
                    chunk=chunk,
                    embedding=validated_vector,
                    model_name=self.model_name,
                    dimensions=self.dimensions,
                )
            )
        return embedded_chunks

    def embed_prepared_documents(self, documents: list[EmbeddingReadyDocument]) -> list[EmbeddedDocument]:
        if not documents:
            return []
        if not all(isinstance(document, EmbeddingReadyDocument) for document in documents):
            raise TypeError("All inputs must be EmbeddingReadyDocument instances.")

        vectors = self.embed_texts([document.content for document in documents])

        return [
            EmbeddedDocument(
                document=document,
                embedding=vector,
                model_name=self.model_name,
                dimensions=self.dimensions,
            )
            for document, vector in zip(documents, vectors, strict=True)
        ]

    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        instructed_query = self.QUERY_INSTRUCTION + query.strip()
        try:
            vector = self.embeddings.embed_query(instructed_query)
        except Exception as exc:
            raise RuntimeError("Failed to generate query embedding.") from exc

        return self.validate_vector(vector)
