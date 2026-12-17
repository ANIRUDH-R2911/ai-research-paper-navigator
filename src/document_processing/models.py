from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractedElement(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    element_id: str = Field(min_length=1)
    element_type: str = Field(min_length=1)
    content: str = ""
    page_number: int | None = Field(default=None, ge=1)
    reading_order: int = Field(ge=0)
    hierarchy_level: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)
    caption: str | None = None
    bbox: dict[str, float] | None = None
    source_metadata: dict[str, object] = Field(default_factory=dict)


class ExtractedPage(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, validate_assignment=True)
    page_number: int = Field(ge=1)
    text: str
    is_empty: bool
    element_ids: list[str] = Field(default_factory=list)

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
    elements: list[ExtractedElement] = Field(default_factory=list)
    pdf_metadata: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_pages_and_elements(self) -> "ExtractedDocument":
        if len(self.pages) != self.page_count:
            raise ValueError("page_count must match the number of extracted page records.")

        expected_numbers = list(range(1, self.page_count + 1))
        actual_numbers = [page.page_number for page in self.pages]
        if actual_numbers != expected_numbers:
            raise ValueError("Extracted pages must be sequential and start at page 1.")

        element_ids = [element.element_id for element in self.elements]
        if len(element_ids) != len(set(element_ids)):
            raise ValueError("Extracted element IDs must be unique.")
        for element in self.elements:
            if element.page_number is not None and element.page_number > self.page_count:
                raise ValueError("An element cannot reference a page beyond page_count.")
        return self


class DownloadResult(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    paper_id: UUID
    pdf_path: Path
    file_size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    was_cached: bool = False
