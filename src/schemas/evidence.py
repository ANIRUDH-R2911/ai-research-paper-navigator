from typing import Annotated
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.chunk import DocumentChunk

NonEmptyString = Annotated[str, Field(min_length=1)]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    evidence_id: UUID = Field(default_factory=uuid4)
    source_label: NonEmptyString | None = None
    chunk: DocumentChunk
    retrieval_rank: int | None = Field(default=None, ge=1)
    retrieval_score: float | None = None
    retrieval_method: NonEmptyString | None = None
