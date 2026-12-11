from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractedPage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    page_number: int = Field(ge=1)
    text: str
    is_empty: bool

    @model_validator(mode="after")
    def validate_empty_status(self) -> "ExtractedPage":
        if self.is_empty != (not self.text.strip()):
            raise ValueError("is_empty must match whether page text is empty.")
        return self

class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    paper_id: UUID
    title: str = Field(min_length=1)
    source_provider: Literal["openalex", "arxiv", "user_upload"]
    pdf_path: Path
    page_count: int = Field(ge=1)
    pages: list[ExtractedPage]
    pdf_metadata: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_pages(self) -> "ExtractedDocument":
        if len(self.pages) != self.page_count:
            raise ValueError("page_count must match the number of extracted page records.")

        expected_numbers = list(range(1, self.page_count + 1))
        actual_numbers = [page.page_number for page in self.pages]
        if actual_numbers != expected_numbers:
            raise ValueError("Extracted pages must be sequential and start at page 1.")

        return self

class DownloadResult(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    paper_id: UUID
    pdf_path: Path
    file_size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    was_cached: bool = False