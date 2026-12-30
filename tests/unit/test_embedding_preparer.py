from uuid import uuid4

import pytest

from src.embeddings.preparer import EmbeddingPreparer
from src.schemas.chunk import DocumentChunk


class FakeTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        tokens = text.split()
        return [0, *range(len(tokens))] if add_special_tokens else list(range(len(tokens)))


@pytest.fixture
def preparer():
    return EmbeddingPreparer(token_budget=16, tokenizer=FakeTokenizer())


@pytest.fixture
def make_chunk():
    def make(content: str, chunk_type: str = "text") -> DocumentChunk:
        return DocumentChunk(
            paper_id=uuid4(),
            chunk_index=0,
            content=content,
            page_number=6,
            section="3.4 Embeddings and Softmax",
            source_metadata={
                "chunk_type": chunk_type,
                "element_ids": ["#/tables/0"] if chunk_type == "table" else ["#/texts/1"],
            },
        )

    return make


def test_short_chunk_is_preserved(preparer, make_chunk):
    chunk = make_chunk("Attention uses learned representations.")
    result = preparer.prepare_chunk(chunk)
    assert len(result) == 1
    assert result[0].content == chunk.content
    assert result[0].transformation_type == "none"
    assert result[0].token_count == preparer.count_tokens(chunk.content)


def test_short_chunk_preserves_provenance(preparer, make_chunk):
    chunk = make_chunk("A short research passage.")
    result = preparer.prepare_chunk(chunk)[0]
    assert result.source_chunk_id == chunk.chunk_id
    assert result.paper_id == chunk.paper_id
    assert result.chunk_index == chunk.chunk_index
    assert result.page_number == chunk.page_number
    assert result.section == chunk.section
    assert result.source_metadata == chunk.source_metadata


def test_oversized_markdown_table_is_split_by_complete_rows(preparer, make_chunk):
    content = (
        "Table 1: Model results\n\n"
        "| Model | Score |\n"
        "|-------|-------|\n"
        "| Alpha | 91 |\n"
        "| Beta | 92 |\n"
        "| Gamma | 93 |\n"
        "| Delta | 94 |\n"
    )
    chunk = make_chunk(content, "table")
    result = preparer.prepare_chunk(chunk)
    assert len(result) > 1
    assert all(item.transformation_type == "table_row_group" for item in result)
    assert all(item.group_count == len(result) for item in result)
    assert [item.group_index for item in result] == list(range(len(result)))
    for item in result:
        assert "Table 1: Model results" in item.content
        assert "| Model | Score |" in item.content
        assert "|-------|-------|" not in item.content
        assert preparer.count_tokens(item.content) <= preparer.token_budget


def test_all_table_rows_are_preserved_exactly_once(preparer, make_chunk):
    rows = [
        "| Alpha | 91 |",
        "| Beta | 92 |",
        "| Gamma | 93 |",
        "| Delta | 94 |",
    ]
    content = "Table 1: Model results\n\n| Model | Score |\n|-------|-------|\n" + "\n".join(rows)
    result = preparer.prepare_chunk(make_chunk(content, "table"))
    combined = "\n".join(item.content for item in result)
    for row in rows:
        assert combined.count(row) == 1


def test_oversized_non_table_chunk_fails_explicitly(preparer, make_chunk):
    content = " ".join(f"token{i}" for i in range(40))
    chunk = make_chunk(content)
    with pytest.raises(ValueError, match="not a supported Markdown table"):
        preparer.prepare_chunk(chunk)


def test_original_chunk_is_not_modified(preparer, make_chunk):
    content = (
        "Table 1: Model results\n\n"
        "| Model | Score |\n"
        "|-------|-------|\n"
        "| Alpha | 91 |\n"
        "| Beta | 92 |\n"
        "| Gamma | 93 |\n"
        "| Delta | 94 |"
    )
    chunk = make_chunk(content, "table")
    original_content = chunk.content
    original_metadata = chunk.source_metadata.copy()
    preparer.prepare_chunk(chunk)
    assert chunk.content == original_content
    assert chunk.source_metadata == original_metadata


def test_empty_input_returns_empty_list(preparer):
    assert preparer.prepare_chunks([]) == []


def test_invalid_input_type_is_rejected(preparer):
    with pytest.raises(TypeError, match="DocumentChunk"):
        preparer.prepare_chunks(["not a chunk"])


def test_markdown_separator_is_detected():
    assert EmbeddingPreparer.is_markdown_separator("|------|------|")


def test_markdown_alignment_separator_is_detected():
    assert EmbeddingPreparer.is_markdown_separator("|:-----|-----:|")


def test_regular_table_row_is_not_separator():
    assert not EmbeddingPreparer.is_markdown_separator("| base | 6 | 512 |")


def test_repeated_preparation_generates_same_embedding_id(preparer, make_chunk):
    chunk = make_chunk("Attention uses learned representations.")
    first = preparer.prepare_chunk(chunk)[0]
    second = preparer.prepare_chunk(chunk)[0]
    assert first.embedding_id == second.embedding_id


def test_different_chunks_generate_different_embedding_ids(preparer, make_chunk):
    first_chunk = make_chunk("Attention uses learned representations.")
    second_chunk = make_chunk("Transformers use self-attention.")
    first = preparer.prepare_chunk(first_chunk)[0]
    second = preparer.prepare_chunk(second_chunk)[0]
    assert first.embedding_id != second.embedding_id


def test_different_table_groups_have_distinct_stable_ids(preparer, make_chunk):
    content = (
        "Table 1: Model results\n\n"
        "| Model | Score |\n"
        "|-------|-------|\n"
        "| Alpha | 91 |\n"
        "| Beta | 92 |\n"
        "| Gamma | 93 |\n"
        "| Delta | 94 |\n"
    )
    chunk = make_chunk(content, "table")
    first_run = preparer.prepare_chunk(chunk)
    second_run = preparer.prepare_chunk(chunk)
    assert len(first_run) > 1
    assert [item.embedding_id for item in first_run] == [item.embedding_id for item in second_run]
    assert len({item.embedding_id for item in first_run}) == len(first_run)


def test_different_papers_generate_different_embedding_ids(preparer, make_chunk):
    first_chunk = make_chunk("Attention mechanisms.")
    second_chunk = make_chunk("Attention mechanisms.")
    second_chunk.chunk_id = first_chunk.chunk_id
    first = preparer.prepare_chunk(first_chunk)[0]
    second = preparer.prepare_chunk(second_chunk)[0]
    assert first.source_chunk_id == second.source_chunk_id
    assert first.paper_id != second.paper_id
    assert first.embedding_id != second.embedding_id


def test_table_groups_preserve_original_chunk_index(preparer, make_chunk):
    content = (
        "Table 1: Model results\n\n"
        "| Model | Score |\n"
        "|-------|-------|\n"
        "| Alpha | 91 |\n"
        "| Beta | 92 |\n"
        "| Gamma | 93 |\n"
        "| Delta | 94 |\n"
    )
    chunk = make_chunk(content, "table")
    chunk.chunk_index = 46
    result = preparer.prepare_chunk(chunk)
    assert len(result) > 1
    assert all(item.chunk_index == 46 for item in result)
