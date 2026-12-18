from pathlib import Path
from uuid import uuid4

from src.document_processing.chunker import DocumentChunker
from src.document_processing.models import (
    ExtractedDocument,
    ExtractedElement,
    ExtractedPage,
)


def test_docling_elements_produce_structure_preserving_chunks():
    paper_id = uuid4()

    elements = [
        ExtractedElement(
            element_id="/body/heading",
            element_type="section_header",
            content="1 Introduction",
            reading_order=0,
            hierarchy_level=0,
            section_path=["1 Introduction"],
            page_number=1,
        ),
        ExtractedElement(
            element_id="/body/paragraph",
            element_type="paragraph",
            content="This paper introduces a novel research method.",
            reading_order=1,
            hierarchy_level=1,
            section_path=["1 Introduction"],
            page_number=1,
        ),
        ExtractedElement(
            element_id="/body/table",
            element_type="table",
            content="| Method | Score |\n|---|---|\n| Proposed | 95 |",
            caption="Table 1: Evaluation results",
            reading_order=2,
            hierarchy_level=1,
            section_path=["1 Introduction"],
            page_number=1,
        ),
        ExtractedElement(
            element_id="/body/picture",
            element_type="picture",
            content="",
            caption="Figure 1: System architecture",
            reading_order=3,
            hierarchy_level=1,
            section_path=["1 Introduction"],
            page_number=2,
        ),
    ]

    document = ExtractedDocument(
        paper_id=paper_id,
        title="Docling Integration Test",
        source_provider="arxiv",
        pdf_path=Path("integration_test.pdf"),
        page_count=2,
        pages=[
            ExtractedPage(
                page_number=1,
                text="Introduction and table content",
                is_empty=False,
                element_ids=[
                    "/body/heading",
                    "/body/paragraph",
                    "/body/table",
                ],
            ),
            ExtractedPage(
                page_number=2,
                text="Figure 1: System architecture",
                is_empty=False,
                element_ids=["/body/picture"],
            ),
        ],
        elements=elements,
        pdf_metadata={
            "extraction_engine": "docling",
        },
    )

    chunks = DocumentChunker().chunk_document(document)

    assert len(chunks) == 3

    assert chunks[0].content == ("This paper introduces a novel research method.")
    assert chunks[1].source_metadata["chunk_type"] == "table"
    assert chunks[2].source_metadata["chunk_type"] == "figure"

    assert chunks[0].section == "1 Introduction"

    assert chunks[1].source_metadata["element_ids"] == ["/body/table"]

    assert chunks[2].page_number == 2

    assert all(chunk.paper_id == paper_id for chunk in chunks)

    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2]


def test_chunking_preserves_multiple_page_provenance():
    elements = [
        ExtractedElement(
            element_id=f"/body/paragraph-{number}",
            element_type="paragraph",
            content=f"Research paragraph {number}.",
            reading_order=number - 1,
            hierarchy_level=1,
            section_path=["2 Methodology"],
            page_number=1 if number == 1 else 2,
        )
        for number in range(1, 4)
    ]

    document = ExtractedDocument(
        paper_id=uuid4(),
        title="Multi-page Research Paper",
        source_provider="arxiv",
        pdf_path=Path("multi_page.pdf"),
        page_count=2,
        pages=[
            ExtractedPage(
                page_number=1,
                text="Research paragraph 1.",
                is_empty=False,
            ),
            ExtractedPage(
                page_number=2,
                text="Research paragraphs 2 and 3.",
                is_empty=False,
            ),
        ],
        elements=elements,
    )

    chunks = DocumentChunker().chunk_document(document)

    assert len(chunks) == 1

    assert chunks[0].source_metadata["page_numbers"] == [1, 2]

    assert chunks[0].source_metadata["element_ids"] == [
        "/body/paragraph-1",
        "/body/paragraph-2",
        "/body/paragraph-3",
    ]

    assert chunks[0].section == "2 Methodology"
