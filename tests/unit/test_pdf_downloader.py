import hashlib
from uuid import uuid4

import httpx
import pytest

from src.academic_search.base import PaperMetadata
from src.document_processing.downloader import PDFDownloader
from src.document_processing.exceptions import PDFDownloadError, PDFValidationError
from src.document_processing.storage import PDFStorage

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"

PDF_URL = "https://example.com/research-paper.pdf"


def create_paper(pdf_url: str | None = PDF_URL) -> PaperMetadata:
    return PaperMetadata(
        paper_id=uuid4(),
        source_provider="arxiv",
        title="Sample Research Paper",
        pdf_url=pdf_url,
    )


def create_downloader(tmp_path, handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    downloader = PDFDownloader(
        storage=PDFStorage(tmp_path),
        client=client,
        retry_backoff_seconds=0,
        **kwargs,
    )
    return downloader, client


def test_download_successfully_saves_pdf(tmp_path):
    def handler(request):
        return httpx.Response(200, content=PDF_BYTES)

    downloader, client = create_downloader(tmp_path, handler)
    try:
        paper = create_paper()
        result = downloader.download(paper)
        assert result.pdf_path.is_file()
        assert result.pdf_path.read_bytes() == PDF_BYTES
        assert result.file_size_bytes == len(PDF_BYTES)
        assert result.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
        assert result.was_cached is False
    finally:
        client.close()


def test_download_rejects_missing_pdf_url(tmp_path):
    downloader = PDFDownloader(storage=PDFStorage(tmp_path))
    paper = create_paper(pdf_url=None)
    with pytest.raises(PDFDownloadError, match="No PDF URL"):
        downloader.download(paper)


def test_download_rejects_non_pdf_content(tmp_path):
    def handler(request):
        return httpx.Response(200, content=b"This is an HTML error page.")

    downloader, client = create_downloader(tmp_path, handler)
    try:
        with pytest.raises(PDFValidationError, match="PDF header"):
            downloader.download(create_paper())

        # paper_directory = tmp_path / str(downloader.storage.storage_root)
        assert not list(tmp_path.rglob("*.part"))
    finally:
        client.close()


def test_download_rejects_file_exceeding_size_limit(tmp_path):
    large_content = b"%PDF-1.4\n" + (b"A" * 100)

    def handler(request):
        return httpx.Response(200, content=large_content)

    downloader, client = create_downloader(tmp_path, handler, max_file_size_bytes=50)
    try:
        with pytest.raises(PDFValidationError, match="maximum file size"):
            downloader.download(create_paper())

        assert not list(tmp_path.rglob("*.part"))
    finally:
        client.close()


def test_download_rejects_oversized_content_length(tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            headers={"content-length": "1000"},
            content=PDF_BYTES,
        )

    downloader, client = create_downloader(tmp_path, handler, max_file_size_bytes=100)
    try:
        with pytest.raises(PDFValidationError, match="maximum file size"):
            downloader.download(create_paper())
    finally:
        client.close()


def test_download_rejects_http_error(tmp_path):
    def handler(request):
        return httpx.Response(404)

    downloader, client = create_downloader(tmp_path, handler)
    try:
        with pytest.raises(PDFDownloadError, match="HTTP 404"):
            downloader.download(create_paper())
    finally:
        client.close()


def test_download_retries_temporary_server_error(tmp_path):
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=PDF_BYTES)

    downloader, client = create_downloader(tmp_path, handler, max_retries=2)
    try:
        result = downloader.download(create_paper())
        assert result.pdf_path.is_file()
        assert request_count == 2
    finally:
        client.close()


def test_download_fails_after_retry_limit(tmp_path):
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        return httpx.Response(503)

    downloader, client = create_downloader(tmp_path, handler, max_retries=2)
    try:
        with pytest.raises(PDFDownloadError, match="after 3 attempts"):
            downloader.download(create_paper())
        assert request_count == 3
    finally:
        client.close()


def test_existing_pdf_is_reused_from_cache(tmp_path):
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, content=PDF_BYTES)

    downloader, client = create_downloader(tmp_path, handler)
    try:
        paper = create_paper()
        first_result = downloader.download(paper)
        second_result = downloader.download(paper)
        assert first_result.was_cached is False
        assert second_result.was_cached is True
        assert first_result.sha256 == second_result.sha256
        assert request_count == 1
    finally:
        client.close()


def test_invalid_cached_pdf_is_removed_and_downloaded_again(tmp_path):
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, content=PDF_BYTES)

    downloader, client = create_downloader(tmp_path, handler)
    try:
        paper = create_paper()
        pdf_path = downloader.storage.get_pdf_path(paper.paper_id)
        pdf_path.parent.mkdir(parents=True)
        pdf_path.write_bytes(b"Invalid PDF content")
        result = downloader.download(paper)
        assert result.pdf_path.read_bytes() == PDF_BYTES
        assert result.was_cached is False
        assert request_count == 1
    finally:
        client.close()


def test_download_does_not_create_partial_files_after_failure(tmp_path):
    def handler(request):
        return httpx.Response(200, content=b"Invalid content")

    downloader, client = create_downloader(tmp_path, handler)
    try:
        with pytest.raises(PDFValidationError):
            downloader.download(create_paper())
        assert not list(tmp_path.rglob("*.part"))
    finally:
        client.close()


def test_force_refresh_downloads_pdf_again(tmp_path):
    refreshed_pdf = b"%PDF-1.5\nUpdated research paper content."
    request_count = 0

    def handler(request):
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            return httpx.Response(200, content=PDF_BYTES)
        return httpx.Response(200, content=refreshed_pdf)

    downloader, client = create_downloader(tmp_path, handler)
    try:
        paper = create_paper()

        first_result = downloader.download(paper)
        refreshed_result = downloader.download(paper, force_refresh=True)
        assert first_result.sha256 == hashlib.sha256(PDF_BYTES).hexdigest()
        assert refreshed_result.sha256 == hashlib.sha256(refreshed_pdf).hexdigest()
        assert refreshed_result.was_cached is False
        assert refreshed_result.pdf_path.read_bytes() == refreshed_pdf
        assert request_count == 2
    finally:
        client.close()
