from pathlib import Path
from uuid import uuid4

import pytest

from src.document_processing.chunker import DocumentChunker
from src.document_processing.models import ExtractedDocument, ExtractedPage


def create_document(pages: list[ExtractedPage]) -> ExtractedDocument:
    return ExtractedDocument(
        paper_id=uuid4(),
        title="Test Research Paper",
        source_provider="arxiv",
        pdf_path=Path("test_paper.pdf"),
        page_count=len(pages),
        pages=pages,
    )

def test_short_page_produces_one_chunk():
    document = create_document([
        ExtractedPage(page_number=1, text="Attention mechanisms improve information processing.",
            is_empty=False,
        )
    ])
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0

def test_long_page_produces_multiple_chunks():
    text = " ".join(["attention"] * 200)
    document = create_document([
        ExtractedPage(page_number=1, text=text, is_empty=False)
    ])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 100 for chunk in chunks)

def test_chunk_indices_are_sequential_across_pages():
    document = create_document([
        ExtractedPage(page_number=1, text=" ".join(["firstpage"] * 100), is_empty=False),
        ExtractedPage(page_number=2, text=" ".join(["secondpage"] * 100), is_empty=False),
    ])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

def test_page_number_is_preserved_for_every_chunk():
    document = create_document([
        ExtractedPage(page_number=1, text=" ".join(["firstpage"] * 100), is_empty=False),
        ExtractedPage(page_number=2, text=" ".join(["secondpage"] * 100), is_empty=False),
    ])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    page_one_chunks = [chunk for chunk in chunks if chunk.page_number == 1]
    page_two_chunks = [chunk for chunk in chunks if chunk.page_number == 2]
    assert page_one_chunks
    assert page_two_chunks
    assert all("firstpage" in chunk.content for chunk in page_one_chunks)
    assert all("secondpage" in chunk.content for chunk in page_two_chunks)

def test_paper_id_is_preserved():
    document = create_document([
        ExtractedPage(page_number=1, text="A short research passage.", is_empty=False)
    ])
    chunks = DocumentChunker().chunk_document(document)
    assert all(chunk.paper_id == document.paper_id for chunk in chunks)

def test_empty_pages_are_skipped():
    document = create_document([
        ExtractedPage(page_number=1, text="", is_empty=True),
        ExtractedPage(page_number=2, text="A valid research passage.", is_empty=False),
    ])
    chunks = DocumentChunker().chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].page_number == 2

def test_all_empty_pages_return_empty_list():
    document = create_document([
        ExtractedPage(page_number=1, text="", is_empty=True),
        ExtractedPage(page_number=2, text="   ", is_empty=True),
    ])
    chunks = DocumentChunker().chunk_document(document)
    assert chunks == []

def test_source_metadata_is_preserved():
    document = create_document([
        ExtractedPage(page_number=1, text="A short research passage.", is_empty=False)
    ])
    chunks = DocumentChunker().chunk_document(document)
    assert chunks[0].source_metadata == {
        "file_name": "test_paper.pdf",
        "document_title": "Test Research Paper",
        "source_provider": "arxiv",
        "extraction_method": "docling",
    }

def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError, match="chunk_size"):
        DocumentChunker(chunk_size=0)

def test_negative_overlap_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        DocumentChunker(chunk_overlap=-1)

def test_overlap_larger_than_chunk_size_is_rejected():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        DocumentChunker(chunk_size=100, chunk_overlap=100)

def test_adjacent_chunks_preserve_overlap():
    text = " ".join([f"word{i}" for i in range(200)])
    document = create_document([
        ExtractedPage(page_number=1, text=text, is_empty=False)
    ])
    chunks = DocumentChunker(chunk_size=100, chunk_overlap=20).chunk_document(document)
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.content.split()[-1] in current.content.split()