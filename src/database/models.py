import json
import math
import re
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.embeddings.models import EmbeddedDocument

type MetadataValue = str | int | float | bool | list[str | int | float | bool]


class VectorRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    embedding_id: UUID
    source_chunk_id: UUID
    paper_id: UUID
    chunk_index: int = Field(ge=0)
    pdf_sha256: str | None = None

    content: str = Field(min_length=1)

    embedding: list[float] = Field(min_length=1)
    model_name: str = Field(min_length=1)
    dimensions: int = Field(gt=0)

    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None

    transformation_type: Literal["none", "table_row_group"]
    group_index: int = Field(ge=0)
    group_count: int = Field(ge=1)
    token_count: int = Field(gt=0)

    source_metadata_json: str = "{}"

    @field_validator("embedding")
    @classmethod
    def validate_embedding_values(cls, values: list[float]) -> list[float]:
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite.")
        return [float(value) for value in values]

    @field_validator("source_metadata_json")
    @classmethod
    def validate_source_metadata_json(cls, value: str) -> str:
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("source_metadata_json must contain valid JSON.") from exc

        if not isinstance(parsed, dict):
            raise ValueError("source_metadata_json must contain a JSON object.")

        return value

    @model_validator(mode="after")
    def validate_dimensions(self) -> "VectorRecord":
        if len(self.embedding) != self.dimensions:
            raise ValueError(f"Embedding length {len(self.embedding)} does not match dimensions {self.dimensions}.")
        if self.group_index >= self.group_count:
            raise ValueError("group_index must be smaller than group_count.")

        return self

    @classmethod
    def from_embedded_document(cls, embedded: EmbeddedDocument, pdf_sha256: str | None = None) -> "VectorRecord":
        document = embedded.document
        return cls(
            embedding_id=document.embedding_id,
            source_chunk_id=document.source_chunk_id,
            paper_id=document.paper_id,
            chunk_index=document.chunk_index,
            pdf_sha256=pdf_sha256,
            content=document.content,
            embedding=embedded.embedding,
            model_name=embedded.model_name,
            dimensions=embedded.dimensions,
            page_number=document.page_number,
            section=document.section,
            transformation_type=document.transformation_type,
            group_index=document.group_index,
            group_count=document.group_count,
            token_count=document.token_count,
            source_metadata_json=json.dumps(
                document.source_metadata,
                ensure_ascii=False,
                sort_keys=True,
            ),
        )

    @property
    def source_metadata(self) -> dict[str, object]:
        return json.loads(self.source_metadata_json)

    def to_metadata(self) -> dict[str, MetadataValue]:
        metadata: dict[str, MetadataValue] = {
            "paper_id": str(self.paper_id),
            "source_chunk_id": str(self.source_chunk_id),
            "chunk_index": self.chunk_index,
            "page_number": self.page_number or 0,
            "section": self.section or "",
            "transformation_type": self.transformation_type,
            "group_index": self.group_index,
            "group_count": self.group_count,
            "token_count": self.token_count,
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "source_metadata_json": self.source_metadata_json,
        }
        if self.pdf_sha256 is not None:
            metadata["pdf_sha256"] = self.pdf_sha256
        return metadata

    @field_validator("pdf_sha256")
    @classmethod
    def validate_pdf_sha256(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError("pdf_sha256 must be a valid SHA-256 hexadecimal digest.")
        return value

    @property
    def record_id(self) -> str:
        return str(self.embedding_id)
