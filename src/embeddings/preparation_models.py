from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EmbeddingReadyDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)

    embedding_id: UUID = Field(default_factory=uuid4)
    source_chunk_id: UUID
    paper_id: UUID

    content: str = Field(min_length=1)

    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)

    transformation_type: Literal["none", "table_row_group"] = "none"
    group_index: int = Field(default=0, ge=0)
    group_count: int = Field(default=1, ge=1)

    token_count: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_transformation_metadata(self) -> "EmbeddingReadyDocument":
        if self.group_index >= self.group_count:
            raise ValueError("group_index must be smaller than group_count.")

        if self.transformation_type == "none":
            if self.group_index != 0 or self.group_count != 1:
                raise ValueError("Untransformed documents must have group_index=0 and group_count=1.")

        return self
