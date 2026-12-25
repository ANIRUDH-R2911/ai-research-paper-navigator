from uuid import UUID

from pydantic import BaseModel, ConfigDict

from src.academic_search.base import PaperMetadata
from src.database.chroma_store import ChromaVectorStore
from src.database.models import VectorRecord
from src.document_processing.chunker import DocumentChunker
from src.document_processing.downloader import PDFDownloader
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult, ExtractedDocument
from src.embeddings.embedder import DocumentEmbedder
from src.embeddings.preparation_models import EmbeddingReadyDocument
from src.embeddings.preparer import EmbeddingPreparer
from src.schemas.chunk import DocumentChunk


class IndexingResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    paper_id: UUID
    download_result: DownloadResult
    extracted_document: ExtractedDocument
    chunks: list[DocumentChunk]
    prepared_documents: list[EmbeddingReadyDocument]
    records: list[VectorRecord]
    stored_record_count: int


class DuplicatePaperResult(BaseModel):
    paper_id: UUID
    pdf_sha256: str
    existing_paper_ids: list[UUID]


class ContentChangedResult(BaseModel):
    paper_id: UUID
    old_pdf_sha256: str | None
    new_pdf_sha256: str


class IndexingService:
    def __init__(
        self,
        downloader: PDFDownloader | None = None,
        extractor: PDFExtractor | None = None,
        chunker: DocumentChunker | None = None,
        preparer: EmbeddingPreparer | None = None,
        embedder: DocumentEmbedder | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.downloader = downloader if downloader is not None else PDFDownloader()
        self.extractor = extractor if extractor is not None else PDFExtractor()
        self.chunker = chunker if chunker is not None else DocumentChunker()
        self.preparer = preparer if preparer is not None else EmbeddingPreparer()
        self.embedder = embedder if embedder is not None else DocumentEmbedder()
        self.vector_store = vector_store if vector_store is not None else ChromaVectorStore()

    def index_paper(
        self,
        paper: PaperMetadata,
        force_reindex: bool = False,
    ) -> IndexingResult | DuplicatePaperResult | ContentChangedResult:
        download_result = self.downloader.download(paper, force_refresh=True)
        existing_records = self.vector_store.get_by_paper_id(paper.paper_id)
        if existing_records and not force_reindex:
            existing_hashes = {record.pdf_sha256 for record in existing_records}
            if download_result.sha256 not in existing_hashes:
                old_pdf_sha256 = next(iter(existing_hashes)) if len(existing_hashes) == 1 else None
                return ContentChangedResult(
                    paper_id=paper.paper_id,
                    old_pdf_sha256=old_pdf_sha256,
                    new_pdf_sha256=download_result.sha256,
                )
        existing_paper_ids = self.vector_store.get_paper_ids_by_pdf_sha256(download_result.sha256)
        other_paper_ids = [existing_id for existing_id in existing_paper_ids if existing_id != paper.paper_id]
        if other_paper_ids:
            return DuplicatePaperResult(
                paper_id=paper.paper_id,
                pdf_sha256=download_result.sha256,
                existing_paper_ids=other_paper_ids,
            )

        extracted_document = self.extractor.extract(paper, download_result)
        chunks = self.chunker.chunk_document(extracted_document)
        if not chunks:
            raise ValueError(f"No chunks were generated for paper: {paper.title}")

        prepared_documents = self.preparer.prepare_chunks(chunks)
        if not prepared_documents:
            raise ValueError(f"No embedding-ready documents were generated for paper: {paper.title}")

        embedded_documents = self.embedder.embed_prepared_documents(prepared_documents)
        records = [
            VectorRecord.from_embedded_document(document, pdf_sha256=download_result.sha256) for document in embedded_documents
        ]
        stored_count = self.vector_store.upsert(records)
        if existing_records:
            new_record_ids = {record.record_id for record in records}
            obsolete_record_ids = [record.record_id for record in existing_records if record.record_id not in new_record_ids]
            self.vector_store.delete_by_ids(obsolete_record_ids)

        return IndexingResult(
            paper_id=paper.paper_id,
            download_result=download_result,
            extracted_document=extracted_document,
            chunks=chunks,
            prepared_documents=prepared_documents,
            records=records,
            stored_record_count=stored_count,
        )
