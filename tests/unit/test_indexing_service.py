from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from src.academic_search.base import PaperMetadata
from src.database.chroma_store import ChromaVectorStore, VectorStoreError
from src.database.models import VectorRecord
from src.document_processing.chunker import DocumentChunker
from src.document_processing.downloader import PDFDownloader
from src.document_processing.exceptions import PDFDownloadError, PDFExtractionError
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult, ExtractedDocument, ExtractedPage
from src.embeddings.embedder import DocumentEmbedder
from src.embeddings.models import EmbeddedDocument
from src.embeddings.preparation_models import EmbeddingReadyDocument
from src.embeddings.preparer import EmbeddingPreparer
from src.schemas.chunk import DocumentChunk
from src.services.indexing_service import ContentChangedResult, DuplicatePaperResult, IndexingService


@dataclass
class IndexingTestContext:
    service: IndexingService
    downloader: MagicMock
    extractor: MagicMock
    chunker: MagicMock
    preparer: MagicMock
    embedder: MagicMock
    vector_store: MagicMock
    paper: PaperMetadata
    download_result: DownloadResult
    extracted_document: ExtractedDocument
    chunk: DocumentChunk
    prepared_document: EmbeddingReadyDocument
    embedded_document: EmbeddedDocument
    record: VectorRecord


def make_test() -> IndexingTestContext:
    """Create a service with mocked dependencies and realistic test data."""

    downloader = MagicMock(spec=PDFDownloader)
    extractor = MagicMock(spec=PDFExtractor)
    chunker = MagicMock(spec=DocumentChunker)
    preparer = MagicMock(spec=EmbeddingPreparer)
    embedder = MagicMock(spec=DocumentEmbedder)
    vector_store = MagicMock(spec=ChromaVectorStore)
    vector_store.get_paper_ids_by_pdf_sha256.return_value = []
    vector_store.get_by_paper_id.return_value = []

    # Create the indexing service
    service = IndexingService(
        downloader=downloader,
        extractor=extractor,
        chunker=chunker,
        preparer=preparer,
        embedder=embedder,
        vector_store=vector_store,
    )

    paper_id = uuid4()
    paper = PaperMetadata(
        paper_id=paper_id,
        source_provider="arxiv",
        title="Test Research Paper",
        pdf_url="https://example.com/test-paper.pdf",
    )
    download_result = DownloadResult(
        paper_id=paper_id,
        pdf_path=Path("test-paper.pdf"),
        file_size_bytes=1024,
        sha256="a" * 64,
    )
    extracted_document = ExtractedDocument(
        paper_id=paper_id,
        title=paper.title,
        source_provider="arxiv",
        pdf_path=Path("test-paper.pdf"),
        page_count=1,
        pages=[
            ExtractedPage(
                page_number=1,
                text="This is extracted research content.",
                is_empty=False,
            )
        ],
    )
    chunk = DocumentChunk(
        paper_id=paper_id,
        chunk_index=0,
        content="This is a research paper chunk.",
        page_number=1,
    )
    prepared_document = EmbeddingReadyDocument(
        source_chunk_id=chunk.chunk_id,
        paper_id=paper_id,
        chunk_index=0,
        content=chunk.content,
        page_number=1,
        token_count=10,
    )
    embedded_document = EmbeddedDocument(
        document=prepared_document,
        embedding=[0.1, 0.2, 0.3],
        model_name="test-model",
        dimensions=3,
    )

    record = VectorRecord.from_embedded_document(
        embedded_document,
        pdf_sha256=download_result.sha256,
    )

    # Configure mocks for a successful pipeline
    downloader.download.return_value = download_result
    extractor.extract.return_value = extracted_document
    chunker.chunk_document.return_value = [chunk]
    preparer.prepare_chunks.return_value = [prepared_document]
    embedder.embed_prepared_documents.return_value = [embedded_document]
    vector_store.upsert.return_value = 1

    return IndexingTestContext(
        service=service,
        downloader=downloader,
        extractor=extractor,
        chunker=chunker,
        preparer=preparer,
        embedder=embedder,
        vector_store=vector_store,
        paper=paper,
        download_result=download_result,
        extracted_document=extracted_document,
        chunk=chunk,
        prepared_document=prepared_document,
        embedded_document=embedded_document,
        record=record,
    )


def test_index_paper_runs_all_pipeline_stages():
    context = make_test()
    result = context.service.index_paper(context.paper)
    context.downloader.download.assert_called_once_with(context.paper, force_refresh=True)
    context.extractor.extract.assert_called_once_with(context.paper, context.download_result)
    context.preparer.prepare_chunks.assert_called_once_with([context.chunk])
    context.embedder.embed_prepared_documents.assert_called_once_with([context.prepared_document])
    context.vector_store.upsert.assert_called_once_with([context.record])
    # Verify indexing result
    assert result.paper_id == context.paper.paper_id
    assert result.download_result == context.download_result
    assert result.extracted_document == context.extracted_document
    assert result.chunks == [context.chunk]
    assert result.prepared_documents == [context.prepared_document]
    assert result.records == [context.record]
    assert result.stored_record_count == 1


def test_index_paper_stops_when_download_fails():
    context = make_test()
    context.downloader.download.side_effect = PDFDownloadError("Unable to download PDF")
    with pytest.raises(PDFDownloadError, match="Unable to download PDF"):
        context.service.index_paper(context.paper)

    context.downloader.download.assert_called_once_with(context.paper, force_refresh=True)
    context.extractor.extract.assert_not_called()
    context.chunker.chunk_document.assert_not_called()
    context.preparer.prepare_chunks.assert_not_called()
    context.embedder.embed_prepared_documents.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_index_paper_stops_when_extraction_fails():
    context = make_test()
    context.extractor.extract.side_effect = PDFExtractionError("Unable to extract PDF")
    with pytest.raises(PDFExtractionError, match="Unable to extract PDF"):
        context.service.index_paper(context.paper)
    context.downloader.download.assert_called_once_with(context.paper, force_refresh=True)
    context.extractor.extract.assert_called_once_with(context.paper, context.download_result)
    context.chunker.chunk_document.assert_not_called()
    context.preparer.prepare_chunks.assert_not_called()
    context.embedder.embed_prepared_documents.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_index_paper_stops_when_no_chunks_are_generated():
    context = make_test()

    context.chunker.chunk_document.return_value = []

    with pytest.raises(ValueError, match="No chunks were generated"):
        context.service.index_paper(context.paper)

    context.chunker.chunk_document.assert_called_once_with(context.extracted_document)
    context.preparer.prepare_chunks.assert_not_called()
    context.embedder.embed_prepared_documents.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_index_paper_stops_when_no_documents_are_prepared():
    context = make_test()

    context.preparer.prepare_chunks.return_value = []

    with pytest.raises(ValueError, match="No embedding-ready documents were generated"):
        context.service.index_paper(context.paper)

    context.preparer.prepare_chunks.assert_called_once_with([context.chunk])
    context.embedder.embed_prepared_documents.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_index_paper_does_not_store_records_when_embedding_fails():
    context = make_test()
    context.embedder.embed_prepared_documents.side_effect = RuntimeError("Embedding model failed")

    with pytest.raises(RuntimeError, match="Embedding model failed"):
        context.service.index_paper(context.paper)

    context.embedder.embed_prepared_documents.assert_called_once_with([context.prepared_document])
    context.vector_store.upsert.assert_not_called()


def test_index_paper_propagates_vector_store_failure():
    context = make_test()

    context.vector_store.upsert.side_effect = VectorStoreError("ChromaDB storage failed")

    with pytest.raises(VectorStoreError, match="ChromaDB storage failed"):
        context.service.index_paper(context.paper)

    context.vector_store.upsert.assert_called_once_with([context.record])


def test_index_paper_returns_duplicate_without_processing():
    context = make_test()
    existing_paper_id = uuid4()
    context.vector_store.get_paper_ids_by_pdf_sha256.return_value = [existing_paper_id]
    result = context.service.index_paper(context.paper)
    assert isinstance(result, DuplicatePaperResult)
    assert result.paper_id == context.paper.paper_id
    assert result.pdf_sha256 == context.download_result.sha256
    assert result.existing_paper_ids == [existing_paper_id]
    context.downloader.download.assert_called_once_with(context.paper, force_refresh=True)
    context.extractor.extract.assert_not_called()
    context.chunker.chunk_document.assert_not_called()
    context.preparer.prepare_chunks.assert_not_called()
    context.embedder.embed_prepared_documents.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_index_paper_detects_changed_content():
    context = make_test()
    old_record = context.record.model_copy(update={"pdf_sha256": "b" * 64})
    context.vector_store.get_by_paper_id.return_value = [old_record]
    result = context.service.index_paper(context.paper)
    assert isinstance(result, ContentChangedResult)
    assert result.paper_id == context.paper.paper_id
    assert result.old_pdf_sha256 == "b" * 64
    assert result.new_pdf_sha256 == context.download_result.sha256
    context.extractor.extract.assert_not_called()
    context.vector_store.upsert.assert_not_called()


def test_force_reindex_replaces_existing_records():
    context = make_test()
    old_record = context.record.model_copy(
        update={
            "embedding_id": uuid4(),
            "pdf_sha256": "b" * 64,
        }
    )
    context.vector_store.get_by_paper_id.return_value = [old_record]
    result = context.service.index_paper(context.paper, force_reindex=True)
    context.extractor.extract.assert_called_once()
    context.embedder.embed_prepared_documents.assert_called_once()
    context.vector_store.upsert.assert_called_once_with([context.record])
    context.vector_store.delete_by_ids.assert_called_once_with([old_record.record_id])
    assert result.records == [context.record]


def test_force_reindex_keeps_old_records_when_embedding_fails():
    context = make_test()
    old_record = context.record.model_copy(
        update={
            "embedding_id": uuid4(),
            "pdf_sha256": "b" * 64,
        }
    )
    context.vector_store.get_by_paper_id.return_value = [old_record]
    context.embedder.embed_prepared_documents.side_effect = RuntimeError("Embedding model failed")
    with pytest.raises(RuntimeError, match="Embedding model failed"):
        context.service.index_paper(context.paper, force_reindex=True)
    context.vector_store.upsert.assert_not_called()
    context.vector_store.delete_by_ids.assert_not_called()


def test_force_reindex_still_blocks_duplicate_paper():
    context = make_test()
    old_record = context.record.model_copy(update={"pdf_sha256": "b" * 64})
    context.vector_store.get_by_paper_id.return_value = [old_record]
    other_paper_id = uuid4()
    context.vector_store.get_paper_ids_by_pdf_sha256.return_value = [other_paper_id]
    result = context.service.index_paper(context.paper, force_reindex=True)
    assert isinstance(result, DuplicatePaperResult)
    assert result.existing_paper_ids == [other_paper_id]
    context.extractor.extract.assert_not_called()
    context.vector_store.upsert.assert_not_called()
    context.vector_store.delete_by_ids.assert_not_called()


def test_force_reindex_allows_reindexing_unchanged_content():
    context = make_test()
    old_record = context.record.model_copy(update={"embedding_id": uuid4()})
    context.vector_store.get_by_paper_id.return_value = [old_record]
    result = context.service.index_paper(context.paper, force_reindex=True)
    assert not isinstance(result, DuplicatePaperResult)
    assert result.records == [context.record]
    context.extractor.extract.assert_called_once()
    context.vector_store.upsert.assert_called_once_with([context.record])
    context.vector_store.delete_by_ids.assert_called_once_with([old_record.record_id])
