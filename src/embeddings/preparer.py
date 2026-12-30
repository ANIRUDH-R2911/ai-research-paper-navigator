from copy import deepcopy
from typing import Protocol

from transformers import AutoTokenizer

from src.embeddings.preparation_models import EmbeddingReadyDocument, generate_embedding_id
from src.schemas.chunk import DocumentChunk


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


class EmbeddingPreparer:
    DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    DEFAULT_TOKEN_BUDGET = 480

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")
        if token_budget <= 0:
            raise ValueError("token_budget must be greater than zero.")

        self.model_name = model_name
        self.token_budget = token_budget
        self._tokenizer = tokenizer

    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except Exception as exc:
                raise RuntimeError(f"Failed to load tokenizer for {self.model_name}.") from exc
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    @staticmethod
    def is_table_row(line: str) -> bool:
        stripped = line.strip()
        return stripped.startswith("|") and stripped.endswith("|")

    def extract_markdown_table(self, content: str) -> tuple[list[str], list[str], list[str]] | None:
        """Return prefix, table lines, and suffix for a simple Markdown table."""
        lines = content.splitlines()
        separator_index = next(
            (index for index, line in enumerate(lines) if self.is_markdown_separator(line)),
            None,
        )
        if separator_index is None or separator_index == 0:
            return None

        header_index = separator_index - 1
        if not self.is_table_row(lines[header_index]):
            return None

        start = header_index
        while start > 0 and self.is_table_row(lines[start - 1]):
            start -= 1

        end = separator_index + 1
        while end < len(lines) and self.is_table_row(lines[end]):
            end += 1

        table_lines = lines[start:end]
        if len(table_lines) < 3:
            return None

        return (
            [line for line in lines[:start] if line.strip()],
            table_lines,
            [line for line in lines[end:] if line.strip()],
        )

    def prepare_unchanged(self, chunk: DocumentChunk) -> EmbeddingReadyDocument:
        token_count = self.count_tokens(chunk.content)
        if token_count > self.token_budget:
            raise ValueError(
                f"Chunk {chunk.chunk_id} has {token_count} tokens, exceeding "
                f"the {self.token_budget}-token budget. "
                "Only oversized Markdown tables are currently supported."
            )

        return EmbeddingReadyDocument(
            embedding_id=generate_embedding_id(paper_id=chunk.paper_id, source_chunk_id=chunk.chunk_id),
            source_chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            page_number=chunk.page_number,
            section=chunk.section,
            source_metadata=deepcopy(chunk.source_metadata),
            token_count=token_count,
        )

    def prepare_table(
        self,
        chunk: DocumentChunk,
        prefix: list[str],
        table_lines: list[str],
        suffix: list[str],
    ) -> list[EmbeddingReadyDocument]:
        header = [table_lines[0]]
        data_start = 1
        if len(table_lines) > 1 and self.is_markdown_separator(table_lines[1]):
            data_start = 2
        rows = table_lines[data_start:]
        context = "\n".join(prefix)
        header_text = "\n".join(header)

        groups: list[list[str]] = []
        current_rows: list[str] = []

        for row_index, row in enumerate(rows, start=1):
            candidate_rows = [*current_rows, row]
            parts = [part for part in (context, header_text, "\n".join(candidate_rows), "\n".join(suffix)) if part]
            candidate_content = "\n\n".join(parts)

            if self.count_tokens(candidate_content) <= self.token_budget:
                current_rows = candidate_rows
                continue

            if not current_rows:
                context_tokens = self.count_tokens(context)
                header_tokens = self.count_tokens(header_text)
                row_tokens = self.count_tokens(row)
                suffix_text = "\n".join(suffix)
                suffix_tokens = self.count_tokens(suffix_text)
                table_line_diagnostics = [
                    {
                        "line_index": index,
                        "tokens": self.count_tokens(line),
                        "characters": len(line),
                        "preview": line[:250],
                    }
                    for index, line in enumerate(table_lines[:5])
                ]
                print("\n--- TABLE HEADER DIAGNOSTICS ---")
                print(f"Total table lines: {len(table_lines)}")
                print(f"Header text characters: {len(header_text)}")
                print(f"Header text tokens: {header_tokens}")
                print(f"Table line diagnostics: {table_line_diagnostics}")
                print("--------------------------------\n")
                raise ValueError(
                    f"Single table row exceeds embedding budget. "
                    f"chunk_index={chunk.chunk_index}, "
                    f"row_index={row_index}, "
                    f"required_tokens={self.count_tokens(candidate_content)}, "
                    f"context_tokens={context_tokens}, "
                    f"header_tokens={header_tokens}, "
                    f"row_tokens={row_tokens}, "
                    f"suffix_tokens={suffix_tokens}, "
                    f"context_preview={context[:250]!r}, "
                    f"suffix_preview={suffix_text[:500]!r}, "
                    f"budget={self.token_budget}"
                )

            groups.append(current_rows)
            current_rows = [row]

            single_row_parts = [part for part in (context, header_text, row, "\n".join(suffix)) if part]
            if self.count_tokens("\n\n".join(single_row_parts)) > self.token_budget:
                required_tokens = self.count_tokens("\n\n".join(single_row_parts))
                raise ValueError(
                    f"Single table row exceeds embedding budget. "
                    f"chunk_index={chunk.chunk_index}, "
                    f"row_index={row_index}, "
                    f"required_tokens={required_tokens}, "
                    f"row_only_tokens={self.count_tokens(row)}, "
                    f"budget={self.token_budget}, "
                    f"row_preview={row[:300]!r}"
                )

        if current_rows:
            groups.append(current_rows)

        if not groups:
            raise ValueError(f"Markdown table in chunk {chunk.chunk_id} contains no data rows.")

        prepared: list[EmbeddingReadyDocument] = []
        group_count = len(groups)

        for group_index, group_rows in enumerate(groups):
            parts = [part for part in (context, header_text, "\n".join(group_rows), "\n".join(suffix)) if part]
            content = "\n\n".join(parts)
            token_count = self.count_tokens(content)

            prepared.append(
                EmbeddingReadyDocument(
                    embedding_id=generate_embedding_id(
                        paper_id=chunk.paper_id,
                        source_chunk_id=chunk.chunk_id,
                        group_index=group_index,
                    ),
                    source_chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    chunk_index=chunk.chunk_index,
                    content=content,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    source_metadata=deepcopy(chunk.source_metadata),
                    transformation_type="table_row_group",
                    group_index=group_index,
                    group_count=group_count,
                    token_count=token_count,
                )
            )

        return prepared

    def prepare_chunk(self, chunk: DocumentChunk) -> list[EmbeddingReadyDocument]:
        if not isinstance(chunk, DocumentChunk):
            raise TypeError("Input must be a DocumentChunk instance.")

        token_count = self.count_tokens(chunk.content)
        if token_count <= self.token_budget:
            return [self.prepare_unchanged(chunk)]

        table = self.extract_markdown_table(chunk.content)
        if table is None:
            raise ValueError(
                f"Chunk {chunk.chunk_id} has {token_count} tokens, exceeding "
                f"the {self.token_budget}-token budget, and is not a supported "
                "Markdown table."
            )
        prefix, table_lines, suffix = table
        return self.prepare_table(chunk, prefix, table_lines, suffix)

    def prepare_chunks(self, chunks: list[DocumentChunk]) -> list[EmbeddingReadyDocument]:
        if not chunks:
            return []
        if not all(isinstance(chunk, DocumentChunk) for chunk in chunks):
            raise TypeError("All inputs must be DocumentChunk instances.")

        prepared: list[EmbeddingReadyDocument] = []
        for chunk in chunks:
            prepared.extend(self.prepare_chunk(chunk))
        return prepared

    @staticmethod
    def is_markdown_separator(line: str) -> bool:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        return bool(cells) and all(bool(cell) and all(char in "-: " for char in cell) and "-" in cell for cell in cells)
