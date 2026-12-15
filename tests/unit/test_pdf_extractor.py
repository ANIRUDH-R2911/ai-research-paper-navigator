import hashlib
from pathlib import Path
from uuid import uuid4

from pypdf import PdfWriter

from src.academic_search.base import PaperMetadata
from src.document_processing.exceptions import PDFExtractionError
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult

def create_paper() -> PaperMetadata:
    return PaperMetadata(
        paper_id=uuid4(),
        source_provider="arxiv",
        title="Sample Research Paper",
    )

def create_pdf(path: Path, paper_id, page_count: int = 2) -> DownloadResult:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)

    writer.add_metadata(
        {
            "/Title": "Test PDF Title",
            "/Author": "Test Author",
            "/Subject": "PDF extraction testing",
        }
    )
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)
    content = path.read_bytes()
    return DownloadResult(
        paper_id=paper_id,
        pdf_path=path,
        file_size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )

def test_extracts_all_pdf_pages(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "research.pdf"
    download_result = create_pdf(pdf_path, paper.paper_id, page_count=3)
    document = PDFExtractor().extract(paper, download_result)
    assert document.paper_id == paper.paper_id
    assert document.title == paper.title
    assert document.source_provider == "arxiv"
    assert document.page_count == 3
    assert len(document.pages) == 3
    assert [page.page_number for page in document.pages] == [1, 2, 3]

def test_blank_pdf_pages_are_marked_empty(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "blank.pdf"
    download_result = create_pdf(pdf_path, paper.paper_id, page_count=2)
    document = PDFExtractor().extract(paper, download_result)
    assert all(page.text == "" for page in document.pages)
    assert all(page.is_empty is True for page in document.pages)

def test_extracts_pdf_metadata(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "metadata.pdf"
    download_result = create_pdf(pdf_path, paper.paper_id)
    document = PDFExtractor().extract(paper, download_result)
    assert document.pdf_metadata["title"] == "Test PDF Title"
    assert document.pdf_metadata["author"] == "Test Author"
    assert document.pdf_metadata["subject"] == "PDF extraction testing"

def test_extracts_page_text_and_preserves_page_numbers(tmp_path, monkeypatch):
    paper = create_paper()
    pdf_path = tmp_path / "text.pdf"
    download_result = create_pdf(pdf_path, paper.paper_id, page_count=3)
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakeReader:
        def __init__(self, path):
            self.is_encrypted = False
            self.pages = [
                FakePage("  First page content  "),
                FakePage(None),
                FakePage("Third page content"),
            ]
            self.metadata = None

    monkeypatch.setattr("src.document_processing.extractor.PdfReader", FakeReader)
    document = PDFExtractor().extract(paper, download_result)
    assert document.pages[0].page_number == 1
    assert document.pages[0].text == "First page content"
    assert document.pages[0].is_empty is False
    assert document.pages[1].page_number == 2
    assert document.pages[1].text == ""
    assert document.pages[1].is_empty is True
    assert document.pages[2].page_number == 3
    assert document.pages[2].text == "Third page content"
    assert document.pages[2].is_empty is False

def test_missing_pdf_raises_extraction_error(tmp_path):
    paper = create_paper()
    missing_path = tmp_path / "missing.pdf"
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=missing_path,
        file_size_bytes=100,
        sha256="a" * 64,
    )
    try:
        PDFExtractor().extract(paper, download_result)
        assert False, "Expected PDFExtractionError"
    except PDFExtractionError as exc:
        assert "does not exist" in str(exc)

def test_malformed_pdf_raises_extraction_error(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "malformed.pdf"
    pdf_path.write_bytes(b"This is not a valid PDF.")
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=pdf_path,
        file_size_bytes=pdf_path.stat().st_size,
        sha256=hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
    )
    try:
        PDFExtractor().extract(paper, download_result)
        assert False, "Expected PDFExtractionError"
    except PDFExtractionError as exc:
        assert "Failed to extract PDF content" in str(exc)

def test_encrypted_pdf_raises_extraction_error(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "encrypted.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("test-password")
    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    content = pdf_path.read_bytes()
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=pdf_path,
        file_size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
    )
    try:
        PDFExtractor().extract(paper, download_result)
        assert False, "Expected PDFExtractionError"
    except PDFExtractionError as exc:
        assert "Encrypted PDFs are not supported" in str(exc)