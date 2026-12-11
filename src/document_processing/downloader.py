
import hashlib
import os
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from src.academic_search.base import PaperMetadata
from src.document_processing.exceptions import (PDFDownloadError, PDFValidationError)
from src.document_processing.models import DownloadResult
from src.document_processing.storage import PDFStorage


class PDFDownloader:
    RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
    def __init__(
        self,
        storage: PDFStorage | None = None,
        timeout: float = 30.0,
        max_file_size_bytes: int = 50 * 1024 * 1024,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        client: httpx.Client | None = None,
        ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        if max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative.")

        self.storage = storage or PDFStorage()
        self.timeout = timeout
        self.max_file_size_bytes = max_file_size_bytes
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.client = client

    def download(self, paper: PaperMetadata) -> DownloadResult:
        if paper.pdf_url is None:
            raise PDFDownloadError(f"No PDF URL is available for paper: {paper.title}")

        pdf_url = str(paper.pdf_url)
        if not pdf_url.startswith(("http://", "https://")):
            raise PDFDownloadError("Only HTTP and HTTPS PDF URLs are supported.")

        destination = self.storage.get_pdf_path(paper.paper_id)
        cached_result = self.get_cached_result(paper.paper_id)
        if cached_result is not None:
            return cached_result

        self.storage.ensure_paper_directory(paper.paper_id)
        client_context = (
            nullcontext(self.client)
            if self.client is not None
            else httpx.Client(timeout=self.timeout, follow_redirects=True)
        )
        with client_context as active_client:
            for attempt in range(self.max_retries + 1):
                try:
                    return self.download_attempt(
                        client=active_client,
                        pdf_url=pdf_url,
                        destination=destination,
                        paper_id=paper.paper_id,
                    )
                except httpx.TransportError as exc:
                    if attempt >= self.max_retries:
                        raise PDFDownloadError(
                            f"Failed to download PDF after "
                            f"{attempt + 1} attempts: {paper.title}"
                        ) from exc
                    time.sleep(self.retry_backoff_seconds * (2**attempt))
        raise PDFDownloadError(f"Unable to download PDF: {paper.title}")

    def download_attempt(
        self,
        client: httpx.Client,
        pdf_url: str,
        destination: Path,
        paper_id: object,
        ) -> DownloadResult:
        temporary_path: Path | None = None
        try:
            with client.stream("GET", pdf_url) as response:
                if response.status_code in self.RETRYABLE_STATUS_CODES:
                    raise httpx.TransportError(f"Retryable HTTP status: {response.status_code}")
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise PDFDownloadError(f"PDF server returned HTTP {response.status_code}.") from exc
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = None
                    if (declared_size is not None and declared_size > self.max_file_size_bytes):
                        raise PDFValidationError("PDF exceeds the configured maximum file size.")

                digest = hashlib.sha256()
                total_bytes = 0
                header_sample = bytearray()
                with NamedTemporaryFile(
                    mode="wb",
                    dir=destination.parent,
                    prefix=".paper-",
                    suffix=".part",
                    delete=False,
                    ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue

                        total_bytes += len(chunk)
                        if total_bytes > self.max_file_size_bytes:
                            raise PDFValidationError("PDF exceeds the configured maximum file size.")

                        if len(header_sample) < 1024:
                            remaining = 1024 - len(header_sample)
                            header_sample.extend(chunk[:remaining])

                        digest.update(chunk)
                        temporary_file.write(chunk)

                if b"%PDF-" not in header_sample:
                    raise PDFValidationError("Downloaded content does not have a valid PDF header.")

                os.replace(temporary_path, destination)
                temporary_path = None
                return DownloadResult(
                    paper_id=paper_id,
                    pdf_path=destination,
                    file_size_bytes=total_bytes,
                    sha256=digest.hexdigest(),
                    was_cached=False,
                )

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def get_cached_result(self, paper_id: object) -> DownloadResult | None:
        pdf_path = self.storage.get_pdf_path(paper_id)
        if not pdf_path.is_file():
            return None

        file_size = pdf_path.stat().st_size
        if (
            file_size == 0
            or file_size > self.max_file_size_bytes
            or not self.is_pdf(pdf_path)
        ):
            pdf_path.unlink(missing_ok=True)
            return None

        return DownloadResult(
            paper_id=paper_id,
            pdf_path=pdf_path,
            file_size_bytes=file_size,
            sha256=self.calculate_shha256(pdf_path),
            was_cached=True,
        )

    @staticmethod
    def is_pdf(pdf_path: Path) -> bool:
        with pdf_path.open("rb") as pdf_file:
            header = pdf_file.read(1024)

        return b"%PDF-" in header

    @staticmethod
    def calculate_shha256(file_path: Path) -> str:
        digest = hashlib.sha256()
        with file_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

        return digest.hexdigest()
