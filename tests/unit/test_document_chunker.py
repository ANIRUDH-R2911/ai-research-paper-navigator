from pathlib import Path
from uuid import uuid4

import pytest

from src.document_processing.chunker import DocumentChunker
from src.document_processing.models import ExtractedDocument, ExtractedElement, ExtractedPage


def create_element(
    element_id: str,
    element_type: str,
    content: str,
    reading_order: int,
    page_number: int = 1,
    section_path: list[str] | None = None,
    caption: str | None = None,
) -> ExtractedElement:

    return ExtractedElement(
        element_id=element_id,
        element_type=element_type,
        content=content,
        page_number=page_number,
        reading_order=reading_order,
        hierarchy_level=len(section_path or []),
        section_path=section_path or [],
        caption=caption,
    )


def create_document(elements: list[ExtractedElement], page_count: int = 2) -> ExtractedDocument:
    return ExtractedDocument(
        paper_id=uuid4(),
        title="Test Research Paper",
        source_provider="arxiv",
        pdf_path=Path("test_paper.pdf"),
        page_count=page_count,
        pages=[
            ExtractedPage(page_number=number, text="Test page content", is_empty=False) 
            for number in range(1, page_count + 1)
        ],
        elements=elements,
    )


def test_short_paragraph_produces_one_chunk():
    document = create_document(
        [
            create_element(
                "element-1",
                "paragraph",
                "Attention mechanisms improve information processing.",
                0,
                section_path=["1 Introduction"],
            )
        ]
    )

    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content.startswith("Attention mechanisms")
    assert chunks[0].section == "1 Introduction"
    assert chunks[0].source_metadata["chunk_type"] == "text"


def test_elements_are_processed_in_reading_order():
    document = create_document(
        [
            create_element("second", "paragraph", "Second passage.", 1),
            create_element("first", "paragraph", "First passage.", 0),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content.index("First passage") < (chunks[0].content.index("Second passage"))


def test_paragraphs_in_same_section_are_grouped():
    document = create_document(
        [
            create_element("p1", "paragraph", "First paragraph.", 0, section_path=["1 Introduction"]),
            create_element("p2", "paragraph", "Second paragraph.", 1, section_path=["1 Introduction"]),
        ]
    )

    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert "First paragraph." in chunks[0].content
    assert "Second paragraph." in chunks[0].content
    assert chunks[0].source_metadata["element_ids"] == ["p1", "p2"]


def test_section_headers_are_context_not_standalone_chunks():
    document = create_document(
        [
            create_element(
                "h1",
                "section_header",
                "1 Introduction",
                0,
                section_path=["1 Introduction"],
            ),
            create_element(
                "p1",
                "paragraph",
                "Introduction passage.",
                1,
                section_path=["1 Introduction"],
            ),
        ]
    )

    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert "Introduction passage" in chunks[0].content
    assert "1 Introduction" not in chunks[0].content
    assert chunks[0].section == "1 Introduction"


def test_different_sections_produce_separate_chunks():
    document = create_document(
        [
            create_element(
                "p1",
                "paragraph",
                "Introduction passage.",
                0,
                section_path=["1 Introduction"],
            ),
            create_element(
                "h2",
                "section_header",
                "2 Methodology",
                1,
                section_path=["2 Methodology"],
            ),
            create_element(
                "p2",
                "paragraph",
                "Methodology passage.",
                2,
                section_path=["2 Methodology"],
            ),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 2
    assert chunks[0].section == "1 Introduction"
    assert chunks[1].section == "2 Methodology"


def test_long_text_produces_multiple_chunks():
    content = " ".join(["attention"] * 300)
    document = create_document([create_element("p1", "paragraph", content, 0)])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 for chunk in chunks)


def test_oversized_table_is_preserved_intact():
    table_content = "| Method | Score |\n|---|---|\n" + "\n".join(f"| Method {i} | {i} |" for i in range(100))
    document = create_document(
        [
            create_element(
                "table-1",
                "table",
                table_content,
                0,
                caption="Table 1: Evaluation results",
            )
        ]
    )
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content.startswith("Table 1: Evaluation results")
    assert "| Method 99 | 99 |" in chunks[0].content
    assert chunks[0].source_metadata["chunk_type"] == "table"


def test_table_caption_and_content_are_preserved():
    document = create_document(
        [
            create_element(
                "table-1",
                "table",
                "| Model | Accuracy |\n|---|---|\n| A | 95 |",
                0,
                caption="Table 1: Model comparison",
            )
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert "Table 1: Model comparison" in chunks[0].content
    assert "Accuracy" in chunks[0].content
    assert chunks[0].source_metadata["chunk_type"] == "table"


def test_figure_creates_caption_based_chunk():
    document = create_document(
        [
            create_element(
                "figure-1",
                "picture",
                "",
                0,
                caption="Figure 1: System architecture",
            )
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert "System architecture" in chunks[0].content
    assert chunks[0].source_metadata["chunk_type"] == "figure"
    assert chunks[0].source_metadata["element_ids"] == ["figure-1"]


def test_figure_without_caption_is_skipped():
    document = create_document([create_element("figure-1", "picture", "", 0)])
    chunks = DocumentChunker().chunk_document(document)
    assert chunks == []


def test_formula_is_preserved_as_standalone_chunk():
    formula = r"E = mc^2"
    document = create_document([create_element("formula-1", "formula", formula, 0)])
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content == formula
    assert chunks[0].source_metadata["chunk_type"] == "formula"


def test_list_items_are_grouped_without_splitting():
    document = create_document(
        [
            create_element("l1", "list_item", "1. First item", 0),
            create_element("l2", "list_item", "2. Second item", 1),
            create_element("l3", "list_item", "3. Third item", 2),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert "First item" in chunks[0].content
    assert "Second item" in chunks[0].content
    assert "Third item" in chunks[0].content
    assert chunks[0].source_metadata["chunk_type"] == "list"
    assert chunks[0].source_metadata["element_ids"] == ["l1", "l2", "l3"]


def test_text_and_table_remain_separate():
    document = create_document(
        [
            create_element("p1", "paragraph", "Research explanation.", 0),
            create_element("t1", "table", "| A | B |\n|---|---|\n| 1 | 2 |", 1),
            create_element("p2", "paragraph", "Following explanation.", 2),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 3
    assert chunks[0].source_metadata["chunk_type"] == "text"
    assert chunks[1].source_metadata["chunk_type"] == "table"
    assert chunks[2].source_metadata["chunk_type"] == "text"


def test_page_provenance_is_preserved():
    document = create_document(
        [
            create_element("p1", "paragraph", "Page one content.", 0, page_number=1),
            create_element("p2", "paragraph", "Page two content.", 1, page_number=2),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].source_metadata["page_numbers"] == [1, 2]


def test_element_provenance_is_preserved():
    document = create_document(
        [
            create_element("p1", "paragraph", "First passage.", 0),
            create_element("p2", "paragraph", "Second passage.", 1),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    metadata = chunks[0].source_metadata
    assert metadata["element_ids"] == ["p1", "p2"]
    assert metadata["element_types"] == ["paragraph", "paragraph"]
    assert metadata["reading_order_start"] == 0
    assert metadata["reading_order_end"] == 1


def test_chunk_indices_are_sequential():
    document = create_document(
        [
            create_element("p1", "paragraph", "First passage.", 0),
            create_element("t1", "table", "| A | B |\n|---|---|\n| 1 | 2 |", 1),
            create_element("f1", "formula", "x = y", 2),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_paper_id_is_preserved():
    document = create_document([create_element("p1", "paragraph", "Research passage.", 0)])
    chunks = DocumentChunker().chunk_document(document)
    assert all(chunk.paper_id == document.paper_id for chunk in chunks)


def test_source_metadata_is_preserved():
    document = create_document([create_element("p1", "paragraph", "Research passage.", 0)])
    chunks = DocumentChunker().chunk_document(document)
    metadata = chunks[0].source_metadata
    assert metadata["file_name"] == "test_paper.pdf"
    assert metadata["document_title"] == "Test Research Paper"
    assert metadata["source_provider"] == "arxiv"
    assert metadata["extraction_method"] == "docling"


def test_legacy_page_only_documents_remain_supported():
    document = ExtractedDocument(
        paper_id=uuid4(),
        title="Legacy Test Paper",
        source_provider="arxiv",
        pdf_path=Path("legacy.pdf"),
        page_count=1,
        pages=[
            ExtractedPage(
                page_number=1,
                text="Legacy extracted page content.",
                is_empty=False,
            )
        ],
        elements=[],
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].content == "Legacy extracted page content."
    assert chunks[0].source_metadata["page_numbers"] == [1]


def test_empty_documents_return_empty_chunks():
    document = ExtractedDocument(
        paper_id=uuid4(),
        title="Empty Test Paper",
        source_provider="arxiv",
        pdf_path=Path("empty.pdf"),
        page_count=1,
        pages=[
            ExtractedPage(
                page_number=1,
                text="",
                is_empty=True,
            )
        ],
        elements=[],
    )
    chunks = DocumentChunker().chunk_document(document)
    assert chunks == []


@pytest.mark.parametrize(
    "chunk_size, overlap, message",
    [
        (0, 0, "chunk_size"),
        (-1, 0, "chunk_size"),
        (100, -1, "cannot be negative"),
        (100, 100, "smaller than chunk_size"),
    ],
)
def test_invalid_chunk_configuration(chunk_size, overlap, message):
    with pytest.raises(ValueError, match=message):
        DocumentChunker(chunk_size=chunk_size, chunk_overlap=overlap)


def test_duplicate_standalone_figure_caption_is_suppressed():
    caption = "Figure 1: The Transformer architecture."
    document = create_document(
        [
            create_element(
                "picture-1",
                "picture",
                "",
                0,
                caption=caption,
                section_path=["3 Model Architecture"],
            ),
            create_element(
                "caption-1",
                "caption",
                caption,
                1,
                section_path=["3 Model Architecture"],
                caption=caption,
            ),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].source_metadata["chunk_type"] == "figure"
    assert "Figure 1" in chunks[0].content


def test_duplicate_standalone_table_caption_is_suppressed():
    caption = "Table 1: Evaluation results."
    document = create_document(
        [
            create_element(
                "table-1",
                "table",
                f"{caption}\n\n| Model | Score |\n|---|---|\n| A | 95 |",
                0,
                caption=caption,
            ),
            create_element(
                "caption-1",
                "caption",
                caption,
                1,
                caption=caption,
            ),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content.count(caption) == 1
    assert "| A | 95 |" in chunks[0].content


def test_empty_formula_is_skipped():
    document = create_document([create_element("formula-1", "formula", "", 0)])
    assert DocumentChunker().chunk_document(document) == []


def test_footnote_is_preserved_as_separate_chunk():
    document = create_document(
        [
            create_element(
                "p1",
                "text",
                "Self-attention connects all positions.",
                0,
                section_path=["1 Introduction"],
            ),
            create_element(
                "footnote-1",
                "footnote",
                "Work performed while at Google Brain.",
                1,
                section_path=["1 Introduction"],
            ),
            create_element(
                "p2",
                "text",
                "The model uses attention layers.",
                2,
                section_path=["1 Introduction"],
            ),
        ]
    )
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 3
    assert chunks[1].content == "Work performed while at Google Brain."
    assert chunks[1].source_metadata["chunk_type"] == "footnote"
    assert chunks[1].source_metadata["element_ids"] == ["footnote-1"]


def test_list_items_are_packed_within_chunk_size():
    items = [create_element(f"l{i}", "list_item", f"List item {i} " + "x" * 25, i) for i in range(5)]
    document = create_document(items)
    chunks = DocumentChunker(chunk_size=70, chunk_overlap=10).chunk_document(document)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 70 for chunk in chunks)
    assert all(chunk.source_metadata["chunk_type"] == "list" for chunk in chunks)
    extracted_ids = [element_id for chunk in chunks for element_id in chunk.source_metadata["element_ids"]]
    assert extracted_ids == [f"l{i}" for i in range(5)]


def test_oversized_list_item_is_split_individually():
    content = " ".join(["reference"] * 40)
    document = create_document([create_element("list-1", "list_item", content, 0)])
    chunks = DocumentChunker(chunk_size=80, chunk_overlap=10).chunk_document(document)
    assert len(chunks) > 1
    assert all(chunk.source_metadata["element_ids"] == ["list-1"] for chunk in chunks)
    assert all(len(chunk.content) <= 80 for chunk in chunks)


def test_text_chunk_metadata_contains_element_level_provenance():
    element = create_element(
        "p1",
        "text",
        "A paragraph with source provenance.",
        0,
        section_path=["1 Introduction"],
    )
    element.bbox = {"l": 10.0, "t": 20.0, "r": 100.0, "b": 50.0}
    element.source_metadata = {"provenance_count": 1}
    document = create_document([element])
    chunks = DocumentChunker().chunk_document(document)
    source_element = chunks[0].source_metadata["elements"][0]
    assert source_element["element_id"] == "p1"
    assert source_element["page_number"] == 1
    assert source_element["section_path"] == ["1 Introduction"]
    assert source_element["bbox"] == element.bbox
    assert source_element["source_metadata"] == {"provenance_count": 1}


def test_unmatched_caption_is_not_suppressed():
    document = create_document([create_element("caption-1", "caption", "An independent caption.", 0)])
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].content == "An independent caption."
    assert chunks[0].source_metadata["chunk_type"] == "caption"
