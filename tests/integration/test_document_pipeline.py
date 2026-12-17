from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter

from src.academic_search.base import PaperMetadata
from src.document_processing.downloader import PDFDownloader
from src.document_processing.exceptions import PDFExtractionError
from src.document_processing.extractor import PDFExtractor
from src.document_processing.storage import PDFStorage

PDF_URL = "https://example.com/research-paper.pdf"


def create_pdf_bytes():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.add_blank_page(width=612, height=792)
    writer.add_metadata({"/Title": "Integration Test Paper"})
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def create_paper():
    return PaperMetadata(
        source_provider="arxiv",
        title="Integration Test Paper",
        pdf_url=PDF_URL,
    )


def test_download_and_extract_complete_pipeline(tmp_path):
    pdf_bytes = create_pdf_bytes()

    def handler(request):
        return httpx.Response(200, content=pdf_bytes)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        paper = create_paper()
        storage = PDFStorage(tmp_path)
        downloader = PDFDownloader(storage=storage, client=client, retry_backoff_seconds=0)
        download_result = downloader.download(paper)
        document = PDFExtractor().extract(paper, download_result)
        assert download_result.paper_id == paper.paper_id
        assert download_result.pdf_path.is_file()
        assert document.paper_id == paper.paper_id
        assert document.title == paper.title
        assert document.page_count == 2
        assert len(document.pages) == 2
        assert document.pages[0].page_number == 1
        assert document.pages[1].page_number == 2
        assert all(page.is_empty for page in document.pages)
        assert document.pdf_metadata["title"] == "Integration Test Paper"
    finally:
        client.close()


def test_pipeline_reuses_cached_pdf(tmp_path):
    pdf_bytes = create_pdf_bytes()
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, content=pdf_bytes)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        paper = create_paper()
        storage = PDFStorage(tmp_path)
        downloader = PDFDownloader(storage=storage, client=client, retry_backoff_seconds=0)
        first_result = downloader.download(paper)
        second_result = downloader.download(paper)
        document = PDFExtractor().extract(paper, second_result)
        assert first_result.was_cached is False
        assert second_result.was_cached is True
        assert document.paper_id == paper.paper_id
        assert request_count == 1
    finally:
        client.close()


def test_extractor_rejects_download_for_different_paper(tmp_path):
    pdf_bytes = create_pdf_bytes()

    def handler(request):
        return httpx.Response(200, content=pdf_bytes)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        paper = create_paper()
        another_paper = create_paper()
        downloader = PDFDownloader(storage=PDFStorage(tmp_path), client=client, retry_backoff_seconds=0)
        download_result = downloader.download(another_paper)
        with pytest.raises(PDFExtractionError, match="different paper"):
            PDFExtractor().extract(paper, download_result)
    finally:
        client.close()
