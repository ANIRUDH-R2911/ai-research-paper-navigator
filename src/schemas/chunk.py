from typing import Annotated
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

NonEmptyString = Annotated[str, Field(min_length=1)]


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    chunk_id: UUID = Field(default_factory=uuid4)
    paper_id: UUID
    chunk_index: int = Field(ge=0)
    content: NonEmptyString
    page_number: int | None = Field(default=None, ge=1)
    section: str | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)
