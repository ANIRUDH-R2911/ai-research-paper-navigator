from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_processing.models import ExtractedDocument
from src.schemas.chunk import DocumentChunk


class DocumentChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def chunk_document(self, document: ExtractedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        chunk_index = 0
        for page in document.pages:
            if page.is_empty or not page.text.strip():
                continue

            page_chunks = self.splitter.split_text(page.text)
            for content in page_chunks:
                content = content.strip()
                if not content:
                    continue
                chunks.append(
                    DocumentChunk(
                        paper_id=document.paper_id,
                        chunk_index=chunk_index,
                        content=content,
                        page_number=page.page_number,
                        section=None,
                        source_metadata={
                            "file_name": document.pdf_path.name,
                            "document_title": document.title,
                            "source_provider": document.source_provider,
                            "extraction_method": "docling",
                        },
                    )
                )
                chunk_index += 1
        return chunks