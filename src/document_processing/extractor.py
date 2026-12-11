from pathlib import Path

from pypdf import PdfReader

from src.academic_search.base import PaperMetadata
from src.document_processing.exceptions import PDFExtractionError
from src.document_processing.models import (DownloadResult, ExtractedDocument, ExtractedPage)


class PDFExtractor:
    def extract(self, paper: PaperMetadata, download_result: DownloadResult) -> ExtractedDocument:
        pdf_path = Path(download_result.pdf_path)
        if not pdf_path.is_file():
            raise PDFExtractionError(f"PDF file does not exist: {pdf_path}")
        if download_result.paper_id != paper.paper_id:
            raise PDFExtractionError("Download result belongs to a different paper.")

        try:
            reader = PdfReader(str(pdf_path))
            if reader.is_encrypted:
                raise PDFExtractionError(f"Encrypted PDFs are not supported: {paper.title}")

            pages = []
            for page_number, pdf_page in enumerate(reader.pages, start=1):
                extracted_text = pdf_page.extract_text() or ""
                extracted_text = extracted_text.strip()
                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=extracted_text,
                        is_empty=not bool(extracted_text),
                    )
                )
            metadata = reader.metadata
            pdf_metadata = {}
            if metadata is not None:
                pdf_metadata = {
                    "title": metadata.title,
                    "author": metadata.author,
                    "subject": metadata.subject,
                    "creator": metadata.creator,
                    "producer": metadata.producer,
                    "creation_date": (
                        str(metadata.creation_date)
                        if metadata.creation_date is not None
                        else None
                    ),
                    "modification_date": (
                        str(metadata.modification_date)
                        if metadata.modification_date is not None
                        else None
                    ),
                }
            return ExtractedDocument(
                paper_id=paper.paper_id,
                title=paper.title,
                source_provider=paper.source_provider,
                pdf_path=pdf_path,
                page_count=len(pages),
                pages=pages,
                pdf_metadata=pdf_metadata,
            )
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(f"Failed to extract PDF content: {paper.title}") from exc