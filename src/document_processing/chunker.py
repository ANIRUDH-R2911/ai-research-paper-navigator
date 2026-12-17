from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_processing.models import ExtractedDocument, ExtractedElement
from src.schemas.chunk import DocumentChunk


class DocumentChunker:
    """Create structure-preserving chunks from Docling-extracted elements."""

    TEXT_TYPES = {"paragraph", "text", "title", "caption"}
    LIST_TYPES = {"list_item"}
    TABLE_TYPES = {"table"}
    FIGURE_TYPES = {"picture", "chart"}
    FORMULA_TYPES = {"formula", "equation"}

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def base_metadata(self, document: ExtractedDocument) -> dict:
        return {
            "file_name": document.pdf_path.name,
            "document_title": document.title,
            "source_provider": document.source_provider,
            "extraction_method": document.pdf_metadata.get("extraction_engine", "docling"),
        }

    @staticmethod
    def element_metadata(elements: list[ExtractedElement], chunk_type: str) -> dict:
        page_numbers = sorted({element.page_number for element in elements if element.page_number is not None})
        reading_orders = [element.reading_order for element in elements]
        section_path = elements[0].section_path if elements else []
        return {
            "element_ids": [element.element_id for element in elements],
            "element_types": [element.element_type for element in elements],
            "page_numbers": page_numbers,
            "section_path": section_path,
            "reading_order_start": min(reading_orders),
            "reading_order_end": max(reading_orders),
            "chunk_type": chunk_type,
        }

    def create_chunk(
        self,
        document: ExtractedDocument,
        chunks: list[DocumentChunk],
        content: str,
        elements: list[ExtractedElement],
        chunk_type: str,
    ) -> None:
        content = content.strip()
        if not content:
            return

        metadata = self.base_metadata(document)
        if elements:
            metadata.update(self.element_metadata(elements, chunk_type))

        page_numbers = metadata.get("page_numbers", [])
        chunks.append(
            DocumentChunk(
                paper_id=document.paper_id,
                chunk_index=len(chunks),
                content=content,
                page_number=page_numbers[0] if page_numbers else None,
                section=(" > ".join(elements[0].section_path) if elements and elements[0].section_path else None),
                source_metadata=metadata,
            )
        )

    def flush_text_buffer(
        self, document: ExtractedDocument, chunks: list[DocumentChunk], elements: list[ExtractedElement]
    ) -> None:
        if not elements:
            return
        content = "\n\n".join(element.content.strip() for element in elements if element.content.strip())
        if not content:
            return

        for piece in self.splitter.split_text(content):
            self.create_chunk(document=document, chunks=chunks, content=piece, elements=elements, chunk_type="text")

    def flush_list_buffer(
        self, document: ExtractedDocument, chunks: list[DocumentChunk], elements: list[ExtractedElement]
    ) -> None:
        if not elements:
            return

        content = "\n".join(element.content.strip() for element in elements if element.content.strip())
        self.create_chunk(document=document, chunks=chunks, content=content, elements=elements, chunk_type="list")

    def create_structured_chunk(
        self, document: ExtractedDocument, chunks: list[DocumentChunk], element: ExtractedElement, chunk_type: str
    ) -> None:
        if chunk_type == "table":
            parts = []
            if element.caption:
                parts.append(element.caption)

            if element.content:
                parts.append(element.content)

            content = "\n\n".join(parts)

        elif chunk_type == "figure":
            if not element.caption:
                return
            content = f"Figure reference: {element.caption}"

        elif chunk_type == "formula":
            content = element.content

        else:
            content = element.content

        self.create_chunk(document=document, chunks=chunks, content=content, elements=[element], chunk_type=chunk_type)

    def chunk_elements(self, document: ExtractedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        text_buffer: list[ExtractedElement] = []
        list_buffer: list[ExtractedElement] = []
        current_section: list[str] = []
        elements = sorted(document.elements, key=lambda element: element.reading_order)

        def flush_buffers() -> None:
            nonlocal text_buffer, list_buffer
            self.flush_text_buffer(document, chunks, text_buffer)
            self.flush_list_buffer(document, chunks, list_buffer)
            text_buffer = []
            list_buffer = []

        for element in elements:
            element_type = element.element_type.lower()
            if element_type in {"section_header", "heading"}:
                flush_buffers()
                current_section = list(element.section_path)
                continue

            if element.section_path != current_section:
                flush_buffers()
                current_section = list(element.section_path)

            if element_type in self.LIST_TYPES:
                self.flush_text_buffer(document, chunks, text_buffer)
                text_buffer = []
                list_buffer.append(element)
                continue

            if list_buffer:
                self.flush_list_buffer(document, chunks, list_buffer)
                list_buffer = []

            if element_type in self.TABLE_TYPES:
                self.flush_text_buffer(document, chunks, text_buffer)
                text_buffer = []
                self.create_structured_chunk(document, chunks, element, "table")

            elif element_type in self.FIGURE_TYPES:
                self.flush_text_buffer(document, chunks, text_buffer)
                text_buffer = []
                self.create_structured_chunk(document, chunks, element, "figure")

            elif element_type in self.FORMULA_TYPES:
                self.flush_text_buffer(document, chunks, text_buffer)
                text_buffer = []
                self.create_structured_chunk(document, chunks, element, "formula")

            elif element_type in self.TEXT_TYPES:
                if element.content.strip():
                    text_buffer.append(element)

            else:
                if element.content.strip():
                    text_buffer.append(element)

        flush_buffers()
        return chunks

    def chunk_legacy_pages(self, document: ExtractedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for page in document.pages:
            if page.is_empty or not page.text.strip():
                continue

            for content in self.splitter.split_text(page.text):
                self.create_chunk(document=document, chunks=chunks, content=content, elements=[], chunk_type="text")
                chunks[-1].page_number = page.page_number
                chunks[-1].source_metadata["page_numbers"] = [page.page_number]

        return chunks

    def chunk_document(self, document: ExtractedDocument) -> list[DocumentChunk]:
        if document.elements:
            return self.chunk_elements(document)

        return self.chunk_legacy_pages(document)
