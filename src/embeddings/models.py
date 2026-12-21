import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.embeddings.preparation_models import EmbeddingReadyDocument
from src.schemas.chunk import DocumentChunk


class EmbeddedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, arbitrary_types_allowed=True)
    chunk: DocumentChunk
    embedding: list[float] = Field(min_length=1)
    model_name: str = Field(min_length=1)
    dimensions: int = Field(gt=0)

    @field_validator("embedding")
    @classmethod
    def validate_embedding_values(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must all be finite numbers.")
        return values

    @model_validator(mode="after")
    def validate_embedding_dimensions(self) -> "EmbeddedChunk":
        if len(self.embedding) != self.dimensions:
            raise ValueError("Embedding length must match the declared dimensions.")
        return self


class EmbeddedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    document: "EmbeddingReadyDocument"
    embedding: list[float] = Field(min_length=1)
    model_name: str = Field(min_length=1)
    dimensions: int = Field(gt=0)

    @field_validator("embedding")
    @classmethod
    def validate_embedding_values(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must all be finite numbers.")
        return values

    @model_validator(mode="after")
    def validate_embedding_dimensions(self) -> "EmbeddedDocument":
        if len(self.embedding) != self.dimensions:
            raise ValueError("Embedding length must match the declared dimensions.")
        return self
