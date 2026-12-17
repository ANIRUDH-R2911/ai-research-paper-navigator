import hashlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.academic_search.base import PaperMetadata
from src.document_processing.exceptions import PDFExtractionError
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult


def create_paper() -> PaperMetadata:
    return PaperMetadata(paper_id=uuid4(), source_provider="arxiv", title="Sample Research Paper")


def create_download_result(path: Path, paper_id) -> DownloadResult:
    content = b"%PDF-1.4\n% Test PDF fixture\n"
    path.write_bytes(content)

    return DownloadResult(paper_id=paper_id, pdf_path=path, file_size_bytes=len(content),
                          sha256=hashlib.sha256(content).hexdigest())


class FakeItem:
    def __init__(
        self,
        label: str,
        text: str = "",
        page_number: int = 1,
        hierarchy_level: int = 1,
        element_id: str = "/body/test",
        caption: str | None = None,
        ) -> None:
        self.label = label
        self.text = text
        self.self_ref = element_id
        self.caption = caption
        self.prov = [
            SimpleNamespace(
                page_no=page_number,
                bbox=SimpleNamespace(l=10, t=20, r=300, b=100),
            )
        ]

    def export_to_markdown(self, doc) -> str:
        """Return table content in Markdown format."""
        return "| Method | Score |\n|---|---|\n| Proposed | 95 |"

    def caption_text(self, doc) -> str:
        """Return the associated figure or table caption."""
        return self.caption or ""

class FakeDoclingDocument:
    pages = {
        1: object(),
        2: object(),
    }

    def iterate_items(self):
        yield (
            FakeItem(
                label="section_header",
                text="1 Introduction",
                page_number=1,
                hierarchy_level=0,
                element_id="/body/heading",
            ),
            0,
        )
        yield (
            FakeItem(
                label="paragraph",
                text="This paper introduces a research method.",
                page_number=1,
                element_id="/body/paragraph",
            ),
            1,
        )
        yield (
            FakeItem(
                label="table",
                page_number=1,
                element_id="/body/table",
                caption="Table 1: Evaluation results",
            ),
            1,
        )
        yield (
            FakeItem(
                label="picture",
                page_number=2,
                element_id="/body/picture",
                caption="Figure 1: System architecture",
            ),
            1,
        )

class FakeConversionResult:
    def __init__(self, status="success", errors=None) -> None:
        self.status = status
        self.errors = errors or []
        self.document = FakeDoclingDocument()


class FakeConverter:
    def __init__(self, result=None, error=None) -> None:
        self.result = result or FakeConversionResult()
        self.error = error

    def convert(self, pdf_path):
        if self.error is not None:
            raise self.error

        return self.result

def test_extracts_all_pages_and_preserves_page_numbers(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "research.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    extractor = PDFExtractor(converter=FakeConverter())
    document = extractor.extract(paper, download_result)
    assert document.paper_id == paper.paper_id
    assert document.title == paper.title
    assert document.source_provider == "arxiv"
    assert document.page_count == 2
    assert [page.page_number for page in document.pages] == [1, 2]

def test_extracts_structured_elements(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "structured.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    element_types = [element.element_type for element in document.elements]
    assert element_types == [
        "section_header",
        "paragraph",
        "table",
        "picture",
    ]

def test_preserves_section_hierarchy(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "sections.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    paragraph = next(
        element
        for element in document.elements
        if element.element_type == "paragraph"
    )
    assert paragraph.section_path == ["1 Introduction"]

def test_extracts_table_content_and_caption(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "table.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    table = next(
        element
        for element in document.elements
        if element.element_type == "table"
    )
    assert "Proposed" in table.content
    assert "95" in table.content
    assert table.caption == "Table 1: Evaluation results"

def test_preserves_figure_caption_and_page_provenance(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "figure.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    figure = next(
        element
        for element in document.elements
        if element.element_type == "picture"
    )
    assert figure.page_number == 2
    assert figure.caption == "Figure 1: System architecture"
    assert figure.bbox == {"l": 10.0, "t": 20.0, "r": 300.0, "b": 100.0}

def test_builds_page_text_from_elements(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "page-text.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    assert "1 Introduction" in document.pages[0].text
    assert "research method" in document.pages[0].text
    assert "Proposed" in document.pages[0].text
    assert "Figure 1" in document.pages[1].text

def test_preserves_element_ids_on_pages(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "element-ids.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    assert document.pages[0].element_ids == [
        "/body/heading",
        "/body/paragraph",
        "/body/table",
    ]
    assert document.pages[1].element_ids == ["/body/picture"]

def test_records_docling_configuration(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "metadata.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    document = PDFExtractor(converter=FakeConverter()).extract(paper, download_result)
    assert document.pdf_metadata["extraction_engine"] == "docling"
    assert document.pdf_metadata["ocr_enabled"] is False
    assert document.pdf_metadata["table_structure_enabled"] is True
    assert document.pdf_metadata["picture_description_enabled"] is False

def test_missing_pdf_raises_extraction_error(tmp_path):
    paper = create_paper()
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=tmp_path / "missing.pdf",
        file_size_bytes=100,
        sha256="a" * 64,
    )
    with pytest.raises(PDFExtractionError, match="does not exist"):
        PDFExtractor(converter=FakeConverter()).extract(paper, download_result)

def test_rejects_download_for_another_paper(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "wrong-paper.pdf"
    download_result = create_download_result(pdf_path, uuid4())
    with pytest.raises(PDFExtractionError, match="different paper"):
        PDFExtractor(converter=FakeConverter()).extract(paper, download_result)

def test_docling_conversion_failure_raises_extraction_error(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "failed.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    extractor = PDFExtractor(converter=FakeConverter(error=RuntimeError("conversion failed")))
    with pytest.raises(PDFExtractionError, match="Failed to extract PDF content with Docling"):
        extractor.extract(paper, download_result)

def test_docling_failure_status_raises_extraction_error(tmp_path):
    paper = create_paper()
    pdf_path = tmp_path / "failure-status.pdf"
    download_result = create_download_result(pdf_path, paper.paper_id)
    failed_result = FakeConversionResult(
        status="failure",
        errors=["The PDF could not be converted."],
    )
    extractor = PDFExtractor(converter=FakeConverter(result=failed_result))
    with pytest.raises(PDFExtractionError, match="Docling failed to extract PDF"):
        extractor.extract(paper, download_result)