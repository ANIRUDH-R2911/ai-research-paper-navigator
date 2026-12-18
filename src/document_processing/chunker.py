from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_processing.models import ExtractedDocument, ExtractedElement
from src.schemas.chunk import DocumentChunk


class DocumentChunker:
    TEXT_TYPES = {"paragraph", "text", "title"}
    LIST_TYPES = {"list_item"}
    TABLE_TYPES = {"table"}
    FIGURE_TYPES = {"picture", "chart"}
    FORMULA_TYPES = {"formula", "equation"}
    FOOTNOTE_TYPES = {"footnote"}
    HEADING_TYPES = {"section_header", "heading"}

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
            add_start_index=True,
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
        element_details = [
            {
                "element_id": element.element_id,
                "element_type": element.element_type,
                "page_number": element.page_number,
                "reading_order": element.reading_order,
                "hierarchy_level": element.hierarchy_level,
                "section_path": element.section_path,
                "caption": element.caption,
                "bbox": element.bbox,
                "source_metadata": element.source_metadata,
            }
            for element in elements
        ]

        return {
            "element_ids": [element.element_id for element in elements],
            "element_types": [element.element_type for element in elements],
            "elements": element_details,
            "page_numbers": page_numbers,
            "section_path": elements[0].section_path if elements else [],
            "reading_order_start": min(reading_orders) if reading_orders else None,
            "reading_order_end": max(reading_orders) if reading_orders else None,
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
        section_path = elements[0].section_path if elements else []
        chunks.append(
            DocumentChunk(
                paper_id=document.paper_id,
                chunk_index=len(chunks),
                content=content,
                page_number=page_numbers[0] if page_numbers else None,
                section=" > ".join(section_path) if section_path else None,
                source_metadata=metadata,
            )
        )

    def flush_text_buffer(
        self,
        document: ExtractedDocument,
        chunks: list[DocumentChunk],
        elements: list[ExtractedElement],
    ) -> None:
        elements = [element for element in elements if element.content.strip()]
        if not elements:
            return

        parts: list[str] = []
        element_spans: list[tuple[int, int, ExtractedElement]] = []
        position = 0
        for element in elements:
            content = element.content.strip()

            if parts:
                parts.append("\n\n")
                position += 2

            start = position
            parts.append(content)
            position += len(content)
            element_spans.append((start, position, element))

        combined_content = "".join(parts)
        split_documents = self.splitter.create_documents([combined_content])
        for split_document in split_documents:
            piece = split_document.page_content
            start = split_document.metadata.get("start_index")
            if start is None:
                start = combined_content.find(piece)

            end = start + len(piece)
            contributing_elements = [
                element for element_start, element_end, element in element_spans if element_start < end and element_end > start
            ]
            self.create_chunk(
                document=document,
                chunks=chunks,
                content=piece,
                elements=contributing_elements,
                chunk_type="text",
            )

    def flush_list_buffer(
        self,
        document: ExtractedDocument,
        chunks: list[DocumentChunk],
        elements: list[ExtractedElement],
    ) -> None:
        if not elements:
            return

        current_items: list[ExtractedElement] = []
        current_length = 0

        def emit(items: list[ExtractedElement]) -> None:
            if not items:
                return

            content = "\n".join(item.content.strip() for item in items)
            self.create_chunk(
                document=document,
                chunks=chunks,
                content=content,
                elements=items,
                chunk_type="list",
            )

        for element in elements:
            content = element.content.strip()
            if not content:
                continue

            additional_length = len(content) + (1 if current_items else 0)
            if current_items and current_length + additional_length > self.chunk_size:
                emit(current_items)
                current_items = []
                current_length = 0

            if len(content) > self.chunk_size:
                emit(current_items)
                current_items = []
                current_length = 0
                for piece in self.splitter.split_text(content):
                    self.create_chunk(
                        document=document,
                        chunks=chunks,
                        content=piece,
                        elements=[element],
                        chunk_type="list",
                    )
                continue

            current_items.append(element)
            current_length += additional_length

        emit(current_items)

    @staticmethod
    def normalize_caption(value: str | None) -> str:
        if not value:
            return ""
        return " ".join(value.casefold().split())

    def find_duplicate_caption_ids(self, elements: list[ExtractedElement]) -> set[str]:
        suppressed_ids: set[str] = set()

        for index, element in enumerate(elements[:-1]):
            if element.element_type.lower() not in (self.TABLE_TYPES | self.FIGURE_TYPES):
                continue

            next_element = elements[index + 1]

            if next_element.element_type.lower() != "caption":
                continue

            parent_caption = self.normalize_caption(element.caption)
            standalone_caption = self.normalize_caption(next_element.content)
            if parent_caption and standalone_caption and parent_caption == standalone_caption:
                suppressed_ids.add(next_element.element_id)

        return suppressed_ids

    def create_structured_chunk(
        self,
        document: ExtractedDocument,
        chunks: list[DocumentChunk],
        element: ExtractedElement,
        chunk_type: str,
    ) -> None:
        if chunk_type == "table":
            caption = element.caption.strip() if element.caption else ""
            table_content = element.content.strip()

            parts = []
            if caption and self.normalize_caption(table_content).startswith(self.normalize_caption(caption)):
                parts.append(table_content)
            else:
                if caption:
                    parts.append(caption)
                if table_content:
                    parts.append(table_content)

            content = "\n\n".join(parts)

        elif chunk_type == "figure":
            if not element.caption:
                return

            content = f"Figure reference: {element.caption.strip()}"

        elif chunk_type == "formula":
            content = element.content

        elif chunk_type == "footnote":
            content = element.content

        elif chunk_type == "caption":
            content = element.content

        else:
            content = element.content

        self.create_chunk(
            document=document,
            chunks=chunks,
            content=content,
            elements=[element],
            chunk_type=chunk_type,
        )

    def chunk_elements(self, document: ExtractedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        text_buffer: list[ExtractedElement] = []
        list_buffer: list[ExtractedElement] = []
        current_section: list[str] = []
        elements = sorted(document.elements, key=lambda element: element.reading_order)
        suppressed_caption_ids = self.find_duplicate_caption_ids(elements)

        def flush_text() -> None:
            nonlocal text_buffer
            self.flush_text_buffer(document, chunks, text_buffer)
            text_buffer = []

        def flush_list() -> None:
            nonlocal list_buffer
            self.flush_list_buffer(document, chunks, list_buffer)
            list_buffer = []

        def flush_buffers() -> None:
            flush_text()
            flush_list()

        for element in elements:
            element_type = element.element_type.lower()
            if element.element_id in suppressed_caption_ids:
                continue

            if element_type in self.HEADING_TYPES:
                flush_buffers()
                current_section = list(element.section_path)
                continue

            if element.section_path != current_section:
                flush_buffers()
                current_section = list(element.section_path)

            if element_type in self.LIST_TYPES:
                flush_text()
                list_buffer.append(element)
                continue

            if list_buffer:
                flush_list()

            if element_type in self.TABLE_TYPES:
                flush_text()
                self.create_structured_chunk(document, chunks, element, "table")

            elif element_type in self.FIGURE_TYPES:
                flush_text()
                self.create_structured_chunk(document, chunks, element, "figure")

            elif element_type in self.FORMULA_TYPES:
                flush_text()
                if element.content.strip():
                    self.create_structured_chunk(document, chunks, element, "formula")

            elif element_type in self.FOOTNOTE_TYPES:
                flush_text()
                self.create_structured_chunk(document, chunks, element, "footnote")

            elif element_type == "caption":
                flush_text()
                self.create_structured_chunk(document, chunks, element, "caption")

            elif element.content.strip():
                text_buffer.append(element)

        flush_buffers()
        return chunks

    def chunk_legacy_pages(self, document: ExtractedDocument) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for page in document.pages:
            if page.is_empty or not page.text.strip():
                continue

            for content in self.splitter.split_text(page.text):
                self.create_chunk(
                    document=document,
                    chunks=chunks,
                    content=content,
                    elements=[],
                    chunk_type="text",
                )
                chunks[-1].page_number = page.page_number
                chunks[-1].source_metadata["page_numbers"] = [page.page_number]

        return chunks

    def chunk_document(self, document: ExtractedDocument) -> list[DocumentChunk]:
        if document.elements:
            return self.chunk_elements(document)

        return self.chunk_legacy_pages(document)
