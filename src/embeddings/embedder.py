import math

from langchain_core.embeddings import Embeddings

from src.embeddings.models import EmbeddedChunk
from src.schemas.chunk import DocumentChunk


class DocumentEmbedder:
    Default_Model_Name = "BAAI/bge-small-en-v1.5"
    Default_Dimensions = 384
    Query_Instruction = ("Represent this sentence for searching relevant passages: ")

    def __init__(
        self,
        model_name: str = Default_Model_Name,
        dimensions: int = Default_Dimensions,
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
            raise ValueError(
                f"Expected {self.dimensions} embedding dimensions, "
                f"received {len(vector)}."
            )

        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding contains non-finite values.")

        return [float(value) for value in vector]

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
            raise ValueError(
                "The embedding model returned a different number of vectors "
                "than the number of input chunks."
            )

        embedded_chunks = []
        for chunk, vector in zip(chunks, vectors):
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

    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        instructed_query = self.Query_Instruction + query.strip()
        try:
            vector = self.embeddings.embed_query(instructed_query)
        except Exception as exc:
            raise RuntimeError("Failed to generate query embedding.") from exc

        return self.validate_vector(vector)