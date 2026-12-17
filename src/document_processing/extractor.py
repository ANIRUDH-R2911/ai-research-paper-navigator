import logging

from pypdf import PdfReader
from importlib.metadata import version
from pathlib import Path
from typing import Any

from src.academic_search.base import PaperMetadata
from src.document_processing.exceptions import PDFExtractionError
from src.document_processing.models import (DownloadResult, ExtractedDocument, 
                                            ExtractedElement, ExtractedPage)

logger = logging.getLogger(__name__)

class PDFExtractor:
    def __init__(self, converter: Any | None = None) -> None:
        self._converter = converter

    def create_converter(self) -> Any:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (PdfPipelineOptions, TableStructureOptions)
        from docling.document_converter import (DocumentConverter, PdfFormatOption)
        pipeline_options = PdfPipelineOptions(
            do_ocr=False,
            do_table_structure=True,
            do_picture_classification=False,
            do_picture_description=False,
            generate_page_images=False,
            document_timeout=180.0,
        )
        pipeline_options.table_structure_options = TableStructureOptions(do_cell_matching=True)
        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def get_converter(self) -> Any:
        if self._converter is None:
            self._converter = self.create_converter()
        return self._converter

    @staticmethod
    def get_label(item: Any) -> str:
        label = getattr(item, "label", "unknown")
        return str(getattr(label, "value", label)).lower()

    @staticmethod
    def get_page_number(item: Any) -> int | None:
        provenance = getattr(item, "prov", None) or []
        if not provenance:
            return None
        page_number = getattr(provenance[0], "page_no", None)
        return int(page_number) if page_number is not None else None

    @staticmethod
    def get_bbox(item: Any) -> dict[str, float] | None:
        provenance = getattr(item, "prov", None) or []
        if not provenance:
            return None

        bbox = getattr(provenance[0], "bbox", None)
        if bbox is None:
            return None

        coordinates = {}
        for coordinate in ("l", "t", "r", "b"):
            value = getattr(bbox, coordinate, None)
            if value is not None:
                coordinates[coordinate] = float(value)
        return coordinates or None

    @staticmethod
    def get_caption(item: Any, document: Any) -> str | None:
        caption_method = getattr(item, "caption_text", None)
        if not callable(caption_method):
            return None
        caption = caption_method(document)
        caption = caption.strip() if caption else ""
        return caption or None

    def extract_element_content(self, item: Any, label: str, document: Any) -> tuple[str, str | None]:
        caption = None
        if label == "table":
            content = item.export_to_markdown(doc=document)
            caption = self.get_caption(item, document)
            content = item.export_to_markdown(doc=document)
        elif label in {"picture", "chart"}:
            content = ""
            caption = self.get_caption(item, document)
        else:
            content = getattr(item, "text", "") or ""
            if label == "caption":
                caption = content.strip() or None

        return content.strip(), caption

    def extract_elements(self, document: Any) -> list[ExtractedElement]:
        elements = []
        section_stack: list[tuple[int, str]] = []
        for reading_order, (item, level) in enumerate(document.iterate_items()):
            label = self.get_label(item)
            hierarchy_level = max(int(level or 0), 0)
            content, caption = self.extract_element_content(item, label, document)
            if label == "section_header" and content:
                while (section_stack and section_stack[-1][0] >= hierarchy_level):
                    section_stack.pop()
                section_stack.append((hierarchy_level, content))
            section_path = [section_title for _, section_title in section_stack]
            provenance = getattr(item, "prov", None) or []
            elements.append(
                ExtractedElement(
                    element_id=str(getattr(item, "self_ref", f"element-{reading_order}")),
                    element_type=label,
                    content=content,
                    page_number=self.get_page_number(item),
                    reading_order=reading_order,
                    hierarchy_level=hierarchy_level,
                    section_path=section_path,
                    caption=caption,
                    bbox=self.get_bbox(item),
                    source_metadata={
                        "docling_hierarchy_level": hierarchy_level,
                        "provenance_count": len(provenance),
                    },
                )
            )
        return elements

    @staticmethod
    def build_pages(page_count: int, elements: list[ExtractedElement]) -> list[ExtractedPage]:
        pages = []
        for page_number in range(1, page_count + 1):
            page_elements = [
                element
                for element in elements
                if element.page_number == page_number
            ]
            text_parts = []
            for element in page_elements:
                if element.content:
                    text_parts.append(element.content)
                elif element.caption:
                    text_parts.append(element.caption)

            page_text = "\n\n".join(text_parts).strip()
            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=page_text,
                    is_empty=not bool(page_text),
                    element_ids=[element.element_id for element in page_elements],
                )
            )
        return pages

    def extract(self, paper: PaperMetadata, download_result: DownloadResult) -> ExtractedDocument:
        pdf_path = Path(download_result.pdf_path)
        if not pdf_path.is_file():
            raise PDFExtractionError(f"PDF file does not exist: {pdf_path}")
        if download_result.paper_id != paper.paper_id:
            raise PDFExtractionError("Download result belongs to a different paper.")
        try:
            converter = self.get_converter()
            conversion_result = converter.convert(str(pdf_path))
            status = getattr(conversion_result.status, "value", conversion_result.status)
            status_text = str(status).lower()
            if "failure" in status_text:
                errors = getattr(conversion_result, "errors", []) or []
                error_details = "; ".join(str(error) for error in errors)
                raise PDFExtractionError(f"Docling failed to extract PDF: {error_details}")

            docling_document = conversion_result.document
            elements = self.extract_elements(docling_document)
            document_page_numbers = [
                int(page_number)
                for page_number in docling_document.pages
            ]
            element_page_numbers = [
                element.page_number
                for element in elements
                if element.page_number is not None
            ]
            page_count = max(document_page_numbers + element_page_numbers, default=0)
            if page_count == 0:
                raise PDFExtractionError("Docling did not return any page information.")

            pages = self.build_pages(page_count, elements)
            pdf_metadata={
                **self.extract_pdf_metadata(pdf_path),
                "extraction_engine": "docling",
                "docling_version": version("docling"),
                "conversion_status": str(conversion_result.status),
                "ocr_enabled": False,
                "table_structure_enabled": True,
                "picture_description_enabled": False,
            }
            return ExtractedDocument(
                paper_id=paper.paper_id,
                title=paper.title,
                source_provider=paper.source_provider,
                pdf_path=pdf_path,
                page_count=page_count,
                pages=pages,
                elements=elements,
                pdf_metadata=pdf_metadata,
            )
        except PDFExtractionError:
            raise
        except Exception as exc:
            raise PDFExtractionError(
                f"Failed to extract PDF content with Docling: "
                f"{paper.title} | {type(exc).__name__}: {exc}"
                ) from exc

    @staticmethod
    def extract_pdf_metadata(pdf_path: Path) -> dict[str, object]:
        try:
            reader = PdfReader(str(pdf_path), strict=False)
            metadata = reader.metadata
            if metadata is None:
                return {}
            return {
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
        except Exception:
            logger.warning("Could not read embedded PDF metadata: %s", pdf_path, exc_info=True)
            return {}