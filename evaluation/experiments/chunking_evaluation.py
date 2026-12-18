import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.document_processing.chunker import DocumentChunker
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult, ExtractedDocument, ExtractedElement
from src.schemas.paper import PaperMetadata

DEFAULT_PDF = Path("data/papers/attention_is_all_you_need.pdf")
DEFAULT_TOKENIZER = "BAAI/bge-small-en-v1.5"
DEFAULT_RESULTS = Path("evaluation/metrics/chunking_evaluation.json")
DEFAULT_PREVIEW = Path("evaluation/metrics/chunking_preview.md")


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.casefold().split())


def calculate_sha256(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[int], percentage: float = 0.95) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, math.ceil(percentage * len(ordered)) - 1)
    return ordered[index]


def summarize_values(values: list[int], limit: int) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "minimum": 0,
            "average": 0,
            "median": 0,
            "p95": 0,
            "maximum": 0,
            "within_limit": 0,
            "over_limit": 0,
            "within_limit_percentage": 0.0,
        }

    within_limit = sum(value <= limit for value in values)
    return {
        "count": len(values),
        "minimum": min(values),
        "average": round(statistics.fmean(values), 2),
        "median": statistics.median(values),
        "p95": percentile(values),
        "maximum": max(values),
        "within_limit": within_limit,
        "over_limit": len(values) - within_limit,
        "within_limit_percentage": round(100 * within_limit / len(values), 2),
    }


def find_duplicate_caption_ids(elements: list[ExtractedElement]) -> set[str]:
    suppressed_ids = set()
    ordered = sorted(elements, key=lambda element: element.reading_order)
    for index, element in enumerate(ordered[:-1]):
        if element.element_type.lower() not in {"table", "picture", "chart"}:
            continue

        next_element = ordered[index + 1]
        if next_element.element_type.lower() != "caption":
            continue

        parent_caption = normalize_text(element.caption)
        standalone_caption = normalize_text(next_element.content)
        if parent_caption and standalone_caption and parent_caption == standalone_caption:
            suppressed_ids.add(next_element.element_id)

    return suppressed_ids


def get_expected_indexable_elements(document: ExtractedDocument) -> list[ExtractedElement]:
    suppressed_ids = find_duplicate_caption_ids(document.elements)
    expected = []
    for element in document.elements:
        element_type = element.element_type.lower()
        if element.element_id in suppressed_ids:
            continue

        if element_type in {"section_header", "heading"}:
            continue

        if element_type in {"picture", "chart"}:
            if element.caption:
                expected.append(element)
            continue

        if element_type in {"formula", "equation"}:
            if element.content.strip():
                expected.append(element)
            continue

        if element_type == "table":
            if element.content.strip() or element.caption:
                expected.append(element)
            continue

        if element.content.strip():
            expected.append(element)
    return expected


def get_chunk_element_map(chunks: list) -> dict[str, list]:
    element_chunks = defaultdict(list)
    for chunk in chunks:
        element_ids = chunk.source_metadata.get("element_ids", [])
        for element_id in element_ids:
            element_chunks[element_id].append(chunk)
    return element_chunks


def evaluate_element_coverage(document: ExtractedDocument, chunks: list) -> dict[str, Any]:
    expected_elements = get_expected_indexable_elements(document)
    element_chunks = get_chunk_element_map(chunks)
    expected_ids = {element.element_id for element in expected_elements}
    covered_ids = expected_ids.intersection(element_chunks)
    missing_ids = sorted(expected_ids - covered_ids)
    coverage_percentage = 100 * len(covered_ids) / len(expected_ids) if expected_ids else 100.0
    return {
        "expected_elements": len(expected_ids),
        "covered_elements": len(covered_ids),
        "missing_elements": len(missing_ids),
        "coverage_percentage": round(coverage_percentage, 2),
        "missing_element_ids": missing_ids,
    }


def evaluate_duplicate_captions(document: ExtractedDocument, chunks: list) -> dict[str, Any]:
    parent_elements = [
        element
        for element in document.elements
        if element.element_type.lower() in {"table", "picture", "chart"} and element.caption
    ]
    duplicate_captions = []
    missing_captions = []
    for element in parent_elements:
        caption = normalize_text(element.caption)
        matching_chunks = [chunk for chunk in chunks if caption in normalize_text(chunk.content)]
        if len(matching_chunks) > 1:
            duplicate_captions.append(element.element_id)

        elif len(matching_chunks) == 0:
            missing_captions.append(element.element_id)

    return {
        "parent_elements_with_captions": len(parent_elements),
        "captions_appearing_once_or_less": (len(parent_elements) - len(duplicate_captions)),
        "duplicate_caption_count": len(duplicate_captions),
        "missing_caption_count": len(missing_captions),
        "duplicate_caption_element_ids": duplicate_captions,
        "missing_caption_element_ids": missing_captions,
    }


def evaluate_structured_content(document: ExtractedDocument, chunks: list, chunk_size: int) -> dict[str, Any]:
    element_chunks = get_chunk_element_map(chunks)
    tables = [element for element in document.elements if element.element_type.lower() == "table"]
    figures = [element for element in document.elements if element.element_type.lower() in {"picture", "chart"}]
    formulas = [element for element in document.elements if element.element_type.lower() in {"formula", "equation"}]
    footnotes = [element for element in document.elements if element.element_type.lower() == "footnote"]
    list_items = [element for element in document.elements if element.element_type.lower() == "list_item"]
    table_results = []
    for element in tables:
        matching = element_chunks.get(element.element_id, [])
        content_preserved = not element.content.strip() or any(element.content.strip() in chunk.content for chunk in matching)
        table_results.append(
            {
                "element_id": element.element_id,
                "chunk_count": len(matching),
                "intact": len(matching) == 1 and content_preserved,
                "content_preserved": content_preserved,
            }
        )

    figure_results = []
    for element in figures:
        matching = element_chunks.get(element.element_id, [])
        figure_results.append(
            {
                "element_id": element.element_id,
                "has_caption": bool(element.caption),
                "chunk_count": len(matching),
                "correctly_handled": (len(matching) == 1 if element.caption else len(matching) == 0),
            }
        )

    nonempty_formulas = [element for element in formulas if element.content.strip()]
    empty_formulas = [element for element in formulas if not element.content.strip()]
    list_items_covered = [element for element in list_items if element_chunks.get(element.element_id)]
    list_items_within_size = [element for element in list_items if len(element.content.strip()) <= chunk_size]
    list_items_preserved_whole = [
        element
        for element in list_items_within_size
        if any(element.content.strip() in chunk.content for chunk in element_chunks.get(element.element_id, []))
    ]
    return {
        "tables": {
            "total": len(tables),
            "intact": sum(result["intact"] for result in table_results),
            "results": table_results,
        },
        "figures": {
            "total": len(figures),
            "with_caption": sum(bool(element.caption) for element in figures),
            "without_caption": sum(not bool(element.caption) for element in figures),
            "correctly_handled": sum(result["correctly_handled"] for result in figure_results),
            "results": figure_results,
        },
        "formulas": {
            "total": len(formulas),
            "with_content": len(nonempty_formulas),
            "empty_and_skipped": len(empty_formulas),
            "generated_chunks": sum(len(element_chunks.get(element.element_id, [])) for element in nonempty_formulas),
        },
        "footnotes": {
            "total": len(footnotes),
            "covered": sum(bool(element_chunks.get(element.element_id)) for element in footnotes),
        },
        "lists": {
            "total_items": len(list_items),
            "covered_items": len(list_items_covered),
            "items_within_configured_size": len(list_items_within_size),
            "within_size_items_preserved_whole": len(list_items_preserved_whole),
        },
    }


def evaluate_provenance(chunks: list) -> dict[str, Any]:
    element_details = []
    for chunk in chunks:
        element_details.extend(chunk.source_metadata.get("elements", []))

    required_fields = [
        "element_id",
        "element_type",
        "page_number",
        "reading_order",
        "section_path",
    ]
    complete_records = sum(all(detail.get(field) is not None for field in required_fields) for detail in element_details)
    total_records = len(element_details)
    return {
        "element_records": total_records,
        "complete_records": complete_records,
        "incomplete_records": total_records - complete_records,
        "completeness_percentage": round(
            100 * complete_records / total_records if total_records else 100.0,
            2,
        ),
        "records_missing_page_number": sum(detail.get("page_number") is None for detail in element_details),
        "records_missing_bounding_box": sum(detail.get("bbox") is None for detail in element_details),
    }


def evaluate_section_integrity(chunks: list) -> dict[str, Any]:
    inconsistent_chunks = []
    for chunk in chunks:
        details = chunk.source_metadata.get("elements", [])
        section_paths = {tuple(detail.get("section_path") or []) for detail in details}
        if len(section_paths) > 1:
            inconsistent_chunks.append(chunk.chunk_index)

    return {
        "chunks_checked": len(chunks),
        "inconsistent_chunks": len(inconsistent_chunks),
        "inconsistent_chunk_indices": inconsistent_chunks,
        "integrity_percentage": round(
            100 * (len(chunks) - len(inconsistent_chunks)) / len(chunks) if chunks else 100.0,
            2,
        ),
    }


def build_chunk_preview(document: ExtractedDocument, chunks: list, preview_limit: int, max_characters: int) -> str:
    lines = [
        f"# Chunking Preview: {document.title}",
        "",
        f"- Pages: {document.page_count}",
        f"- Generated chunks: {len(chunks)}",
        f"- Previewed chunks: {min(len(chunks), preview_limit)}",
        "",
        "---",
        "",
    ]
    for chunk in chunks[:preview_limit]:
        metadata = chunk.source_metadata
        element_ids = metadata.get("element_ids", [])
        page_numbers = metadata.get("page_numbers", [])
        lines.extend(
            [
                f"## Chunk {chunk.chunk_index}",
                "",
                f"- Type: `{metadata.get('chunk_type', 'unknown')}`",
                f"- Page(s): `{page_numbers}`",
                f"- Section: `{chunk.section or 'Unspecified'}`",
                f"- Element IDs: `{element_ids}`",
                f"- Characters: {len(chunk.content)}",
                "",
                "```text",
                chunk.content[:max_characters],
                "```",
                "",
                "---",
                "",
            ]
        )

    if len(chunks) > preview_limit:
        lines.extend(
            [
                f"*Preview truncated. {len(chunks) - preview_limit} additional chunks were not displayed.*",
                "",
            ]
        )
    return "\n".join(lines)


def run_evaluation(
    pdf_path: Path,
    tokenizer_name: str,
    chunk_size: int,
    chunk_overlap: int,
    max_tokens: int,
    results_path: Path,
    preview_path: Path,
    preview_limit: int,
    preview_max_characters: int,
) -> dict[str, Any]:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path.resolve()}")

    print("\n1. Preparing PDF metadata...")
    paper = PaperMetadata(source_provider="user_upload", title="Attention Is All You Need")
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=pdf_path.resolve(),
        file_size_bytes=pdf_path.stat().st_size,
        sha256=calculate_sha256(pdf_path),
        was_cached=True,
    )

    print("\n2. Extracting PDF structure...")
    start = time.perf_counter()
    document = PDFExtractor().extract(paper, download_result)
    extraction_seconds = time.perf_counter() - start
    print(f"Pages extracted: {document.page_count}")
    print(f"Elements extracted: {len(document.elements)}")
    print(f"Extraction time: {extraction_seconds:.3f}s")

    print("\n3. Generating structure-preserving chunks...")
    chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    start = time.perf_counter()
    chunks = chunker.chunk_document(document)
    chunking_seconds = time.perf_counter() - start
    if not chunks:
        raise ValueError("No chunks were generated from the PDF.")

    print(f"Chunks generated: {len(chunks)}")
    print(f"Chunking time: {chunking_seconds:.3f}s")

    print("\n4. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    character_lengths = [len(chunk.content) for chunk in chunks]
    token_lengths = [
        len(tokenizer.encode(chunk.content, add_special_tokens=True, verbose=False))
        for chunk in chunks
    ]
    character_statistics = summarize_values(character_lengths, chunk_size)
    token_statistics = summarize_values(token_lengths, max_tokens)
    oversized_chunks = []
    for chunk, token_count in zip(chunks, token_lengths, strict=True):
        if token_count > max_tokens:
            metadata = chunk.source_metadata or {}
            oversized_chunks.append(
                {
                    "chunk_id": str(chunk.chunk_id),
                    "chunk_index": chunk.chunk_index,
                    "chunk_type": metadata.get("chunk_type", "unknown"),
                    "page_numbers": metadata.get("page_numbers", []),
                    "element_ids": metadata.get("element_ids", []),
                    "character_count": len(chunk.content),
                    "token_count": token_count,
                }
            )

    print("\n5. Evaluating structural quality...")
    source_element_counts = dict(Counter(element.element_type for element in document.elements))
    chunk_type_counts = dict(Counter(chunk.source_metadata.get("chunk_type", "unknown") for chunk in chunks))
    element_coverage = evaluate_element_coverage(document, chunks)
    caption_validation = evaluate_duplicate_captions(document, chunks)
    structured_validation = evaluate_structured_content(document, chunks, chunk_size)
    provenance = evaluate_provenance(chunks)
    section_integrity = evaluate_section_integrity(chunks)
    results = {
        "schema_version": 1,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "paper": document.title,
        "pdf": pdf_path.name,
        "pdf_sha256": download_result.sha256,
        "pages": document.page_count,
        "tokenizer": tokenizer_name,
        "configuration": {
            "chunk_size_characters": chunk_size,
            "chunk_overlap_characters": chunk_overlap,
            "maximum_embedding_tokens": max_tokens,
        },
        "timings_seconds": {
            "extraction": round(extraction_seconds, 4),
            "chunking": round(chunking_seconds, 4),
        },
        "source_element_counts": source_element_counts,
        "generated_chunks": len(chunks),
        "chunk_type_counts": chunk_type_counts,
        "element_coverage": element_coverage,
        "caption_validation": caption_validation,
        "structured_content": structured_validation,
        "character_statistics": character_statistics,
        "token_statistics": token_statistics,
        "oversized_chunks": oversized_chunks,
        "provenance": provenance,
        "section_integrity": section_integrity,
        "chunk_indices_sequential": ([chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=4), encoding="utf-8")
    preview = build_chunk_preview(document, chunks, preview_limit, preview_max_characters)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(preview, encoding="utf-8")

    print("\n--------- CHUNKING EVALUATION SUMMARY -----------")
    print(f"Pages: {document.page_count}")
    print(f"Source elements: {len(document.elements)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Chunk types: {json.dumps(chunk_type_counts)}")
    print(f"Element coverage: {element_coverage['coverage_percentage']}%")
    print(f"Caption duplicates: {caption_validation['duplicate_caption_count']}")
    print(f"Provenance completeness: {provenance['completeness_percentage']}%")
    print(f"Section integrity: {section_integrity['integrity_percentage']}%")
    print(f"Average characters: {character_statistics['average']}")
    print(f"Average tokens: {token_statistics['average']}")
    print(f"Chunks over {max_tokens} tokens: {token_statistics['over_limit']}")
    print(f"\nResults saved to: {results_path}")
    print(f"Chunk preview saved to: {preview_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate structure-preserving PDF chunking.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help="Path to the research paper PDF.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help="Tokenizer used for token-length evaluation.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS,
    )
    parser.add_argument(
        "--preview-output",
        type=Path,
        default=DEFAULT_PREVIEW,
    )
    parser.add_argument(
        "--preview-chunks",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--preview-max-characters",
        type=int,
        default=1500,
    )
    args = parser.parse_args()
    if args.preview_chunks < 0 or args.preview_max_characters <= 0:
        parser.error("Preview limits must be positive (chunk count may be zero).")

    run_evaluation(
        pdf_path=args.pdf,
        tokenizer_name=args.tokenizer,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_tokens=args.max_tokens,
        results_path=args.output,
        preview_path=args.preview_output,
        preview_limit=args.preview_chunks,
        preview_max_characters=args.preview_max_characters,
    )


if __name__ == "__main__":
    main()
