from datetime import date
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.schemas.paper import PaperMetadata


def test_create_valid_paper():
    paper = PaperMetadata(
        source_provider="arxiv",
        source_record_id="1706.03762",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        arxiv_id="1706.03762",
        publication_date=date(2017, 6, 12),
        publication_year=2017,
        pdf_url="https://arxiv.org/pdf/1706.03762",
        is_open_access=True,
    )
    assert paper.title == "Attention Is All You Need"
    assert len(paper.authors) == 2
    assert paper.publication_year == 2017
    assert isinstance(paper.paper_id, UUID)


def test_paper_id_is_generated_uniquely():
    paper_one = PaperMetadata(source_provider="arxiv", title="Paper One")
    paper_two = PaperMetadata(source_provider="arxiv", title="Paper Two")
    assert paper_one.paper_id != paper_two.paper_id


def test_optional_fields_default_correctly():
    paper = PaperMetadata(source_provider="openalex", title="Example Research Paper")
    assert paper.abstract is None
    assert paper.authors == []
    assert paper.keywords == []
    assert paper.source_metadata == {}
    assert paper.pdf_url is None


def test_invalid_provider_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="google_scholar", title="Example Paper")


def test_empty_title_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="arxiv", title="")


def test_whitespace_only_title_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="arxiv", title="   ")


def test_negative_citation_count_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="openalex", title="Example Paper", citation_count=-1)


def test_invalid_publication_year_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="arxiv", title="Example Paper", publication_year=1000)


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="arxiv", title="Example Paper", unknown_field="unexpected")


def test_invalid_pdf_url_is_rejected():
    with pytest.raises(ValidationError):
        PaperMetadata(source_provider="arxiv", title="Example Paper", pdf_url="not-a-valid-url")


def test_string_whitespace_is_stripped():
    paper = PaperMetadata(source_provider="arxiv", title="  Example Paper  ")
    assert paper.title == "Example Paper"


def test_paper_serialization():
    paper = PaperMetadata(source_provider="arxiv", title="Example Paper", publication_year=2025)
    serialized = paper.model_dump()
    assert serialized["title"] == "Example Paper"
    assert serialized["source_provider"] == "arxiv"
    assert isinstance(serialized["paper_id"], UUID)


def test_assignment_validation():
    paper = PaperMetadata(source_provider="arxiv", title="Example Paper")
    with pytest.raises(ValidationError):
        paper.citation_count = -5
