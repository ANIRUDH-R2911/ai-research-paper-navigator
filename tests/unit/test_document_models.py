from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.document_processing.models import DownloadResult, ExtractedDocument, ExtractedPage


def test_extracted_page_valid():
    page = ExtractedPage(page_number=1, text="Research paper content", is_empty=False)
    assert page.page_number == 1
    assert page.text == "Research paper content"
    assert page.is_empty is False


def test_extracted_page_empty():
    page = ExtractedPage(page_number=1, text="", is_empty=True)
    assert page.is_empty is True


def test_extracted_page_rejects_incorrect_empty_status():
    with pytest.raises(ValidationError):
        ExtractedPage(page_number=1, text="Some content", is_empty=True)


def test_extracted_page_rejects_invalid_page_number():
    with pytest.raises(ValidationError):
        ExtractedPage(page_number=0, text="Content", is_empty=False)


def test_extracted_document_valid():
    paper_id = uuid4()
    document = ExtractedDocument(
        paper_id=paper_id,
        title="Research Paper",
        source_provider="arxiv",
        pdf_path=Path("data/papers/paper.pdf"),
        page_count=2,
        pages=[
            ExtractedPage(page_number=1, text="Page one", is_empty=False),
            ExtractedPage(page_number=2, text="", is_empty=True),
        ],
    )
    assert document.paper_id == paper_id
    assert document.page_count == 2
    assert len(document.pages) == 2


def test_extracted_document_rejects_incorrect_page_count():
    with pytest.raises(ValidationError):
        ExtractedDocument(
            paper_id=uuid4(),
            title="Research Paper",
            source_provider="openalex",
            pdf_path=Path("paper.pdf"),
            page_count=2,
            pages=ExtractedPage(page_number=1, text="Page one", is_empty=False),
        )


def test_extracted_document_rejects_non_sequential_pages():
    with pytest.raises(ValidationError):
        ExtractedDocument(
            paper_id=uuid4(),
            title="Research Paper",
            source_provider="arxiv",
            pdf_path=Path("paper.pdf"),
            page_count=2,
            pages=[
                ExtractedPage(page_number=1, text="Page one", is_empty=False),
                ExtractedPage(page_number=3, text="Page three", is_empty=False),
            ],
        )


def test_download_result_valid():
    result = DownloadResult(
        paper_id=uuid4(),
        pdf_path=Path("paper.pdf"),
        file_size_bytes=1024,
        sha256="a" * 64,
    )
    assert result.file_size_bytes == 1024
    assert result.was_cached is False


def test_download_result_rejects_invalid_hash():
    with pytest.raises(ValidationError):
        DownloadResult(
            paper_id=uuid4(),
            pdf_path=Path("paper.pdf"),
            file_size_bytes=1024,
            sha256="invalid-hash",
        )


def test_download_result_rejects_zero_file_size():
    with pytest.raises(ValidationError):
        DownloadResult(
            paper_id=uuid4(),
            pdf_path=Path("paper.pdf"),
            file_size_bytes=0,
            sha256="a" * 64,
        )
