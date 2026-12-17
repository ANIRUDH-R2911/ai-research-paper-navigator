from datetime import date
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

NonEmptyString = Annotated[str, Field(min_length=1)]


class PaperMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    paper_id: UUID = Field(default_factory=uuid4)
    source_provider: Literal["openalex", "arxiv", "user_upload"]
    source_record_id: str | None = None
    title: NonEmptyString
    abstract: str | None = None
    authors: list[NonEmptyString] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    publication_date: date | None = None
    publication_year: int | None = Field(default=None, ge=1400, le=2100)
    paper_type: str | None = None
    keywords: list[NonEmptyString] = Field(default_factory=list)
    landing_page_url: HttpUrl | None = None
    pdf_url: HttpUrl | None = None
    is_open_access: bool | None = None
    citation_count: int | None = Field(default=None, ge=0)
    source_metadata: dict[str, object] = Field(default_factory=dict)
