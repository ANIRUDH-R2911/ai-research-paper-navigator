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

    def index_paper(self, paper: PaperMetadata) -> IndexingResult:
        download_result = self.downloader.download(paper)
        extracted_document = self.extractor.extract(paper, download_result)
        chunks = self.chunker.chunk_document(extracted_document)
        if not chunks:
            raise ValueError(f"No chunks were generated for paper: {paper.title}")

        prepared_documents = self.preparer.prepare_chunks(chunks)
        if not prepared_documents:
            raise ValueError(f"No embedding-ready documents were generated for paper: {paper.title}")

        embedded_documents = self.embedder.embed_prepared_documents(prepared_documents)
        records = [VectorRecord.from_embedded_document(document) for document in embedded_documents]
        stored_count = self.vector_store.upsert(records)

        return IndexingResult(
            paper_id=paper.paper_id,
            download_result=download_result,
            extracted_document=extracted_document,
            chunks=chunks,
            prepared_documents=prepared_documents,
            records=records,
            stored_record_count=stored_count,
        )
