from pathlib import Path
from uuid import uuid4

from src.document_processing.chunker import DocumentChunker
from src.document_processing.models import ExtractedDocument, ExtractedPage


def test_extracted_document_can_be_chunked_with_provenance():
    paper_id = uuid4()
    document = ExtractedDocument(
        paper_id=paper_id,
        title="Transformer Research Paper",
        source_provider="arxiv",
        pdf_path=Path("transformer_paper.pdf"),
        page_count=2,
        pages=[
            ExtractedPage(page_number=1, text=" ".join(["transformer attention"] * 150),
                is_empty=False),
            ExtractedPage(page_number=2, text=" ".join(["neural networks"] * 150),
                is_empty=False),
        ],
    )
    chunks = DocumentChunker(chunk_size=200, chunk_overlap=30).chunk_document(document)
    assert len(chunks) > 2
    assert all(chunk.paper_id == paper_id for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert any(chunk.page_number == 2 for chunk in chunks)
    assert all(chunk.content.strip() for chunk in chunks)