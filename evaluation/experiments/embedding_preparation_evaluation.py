import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

from src.document_processing.chunker import DocumentChunker
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult
from src.embeddings import DocumentEmbedder, EmbeddingPreparer
from src.schemas.paper import PaperMetadata

DEFAULT_PDF = Path("data/papers/attention_is_all_you_need.pdf")
DEFAULT_OUTPUT = Path("evaluation/metrics/embedding_preparation_evaluation.json")


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_table_rows(content: str) -> list[str]:
    table_lines = []
    table_started = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_started = True
            table_lines.append(stripped)
        elif table_started and not stripped:
            continue
        elif table_started:
            break

    if not table_lines:
        return []

    separator_index = next(
        (
            index
            for index, line in enumerate(table_lines)
            if all(bool(cell.strip()) and set(cell.strip()) <= {"-", ":"} and "-" in cell for cell in line.strip("|").split("|"))
        ),
        None,
    )
    if separator_index is not None:
        return table_lines[separator_index + 1 :]

    return table_lines[1:]


def evaluate_table_row_preservation(original_chunks, prepared_documents):
    original_rows = defaultdict(list)
    prepared_rows = defaultdict(list)
    for chunk in original_chunks:
        if chunk.source_metadata.get("chunk_type") == "table":
            original_rows[chunk.chunk_id].extend(extract_table_rows(chunk.content))

    for document in prepared_documents:
        if document.source_chunk_id in original_rows:
            prepared_rows[document.source_chunk_id].extend(extract_table_rows(document.content))

    results = []
    for chunk_id, rows in original_rows.items():
        expected = Counter(rows)
        actual = Counter(prepared_rows[chunk_id])
        results.append(
            {
                "source_chunk_id": str(chunk_id),
                "original_rows": len(rows),
                "prepared_rows": len(prepared_rows[chunk_id]),
                "all_rows_preserved": expected == actual,
                "missing_rows": list((expected - actual).elements()),
                "unexpected_rows": list((actual - expected).elements()),
            }
        )
    return {
        "tables_evaluated": len(results),
        "tables_preserved": sum(result["all_rows_preserved"] for result in results),
        "all_tables_preserved": all(result["all_rows_preserved"] for result in results),
        "results": results,
    }


def run_evaluation(pdf_path: Path, output_path: Path) -> dict:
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
    print(f"Pages: {document.page_count}")
    print(f"Elements: {len(document.elements)}")
    print(f"Extraction time: {extraction_seconds:.3f}s")

    print("\n3. Generating original chunks...")
    start = time.perf_counter()
    chunks = DocumentChunker().chunk_document(document)
    chunking_seconds = time.perf_counter() - start
    if not chunks:
        raise ValueError("No chunks were generated.")

    print(f"Original chunks: {len(chunks)}")
    print(f"Chunking time: {chunking_seconds:.3f}s")

    print("\n4. Preparing embedding documents...")
    preparer = EmbeddingPreparer(
        model_name=EmbeddingPreparer.DEFAULT_MODEL_NAME,
        token_budget=EmbeddingPreparer.DEFAULT_TOKEN_BUDGET,
    )
    start = time.perf_counter()
    prepared_documents = preparer.prepare_chunks(chunks)
    preparation_seconds = time.perf_counter() - start
    token_counts = [item.token_count for item in prepared_documents]
    over_budget = [item for item in prepared_documents if item.token_count > preparer.token_budget]
    print(f"Prepared documents: {len(prepared_documents)}")
    print(f"Preparation time: {preparation_seconds:.3f}s")
    print(f"Maximum token count: {max(token_counts)}")
    print(f"Documents over budget: {len(over_budget)}")

    print("\n5. Evaluating table preservation...")
    table_results = evaluate_table_row_preservation(chunks, prepared_documents)
    print(f"Tables with all rows preserved: {table_results['tables_preserved']}/{table_results['tables_evaluated']}")

    print("\n6. Generating real embeddings...")
    embedder = DocumentEmbedder(
        model_name=EmbeddingPreparer.DEFAULT_MODEL_NAME,
        dimensions=384,
        device="cpu",
    )
    start = time.perf_counter()
    embedded_documents = embedder.embed_prepared_documents(prepared_documents)
    embedding_seconds = time.perf_counter() - start
    dimensions_valid = all(len(item.embedding) == 384 and item.dimensions == 384 for item in embedded_documents)
    finite_vectors = all(all(math.isfinite(value) for value in item.embedding) for item in embedded_documents)
    vector_norms = [math.sqrt(sum(value * value for value in item.embedding)) for item in embedded_documents]
    results = {
        "schema_version": 1,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "paper": document.title,
        "pdf": pdf_path.name,
        "pdf_sha256": download_result.sha256,
        "model": embedder.model_name,
        "dimensions": embedder.dimensions,
        "device": embedder.device,
        "token_budget": preparer.token_budget,
        "counts": {
            "original_chunks": len(chunks),
            "prepared_documents": len(prepared_documents),
            "embedded_documents": len(embedded_documents),
            "table_groups": sum(item.transformation_type == "table_row_group" for item in prepared_documents),
        },
        "token_statistics": {
            "minimum": min(token_counts),
            "average": round(fmean(token_counts), 2),
            "maximum": max(token_counts),
            "over_budget": len(over_budget),
            "all_within_budget": not over_budget,
        },
        "table_row_preservation": table_results,
        "embedding_validation": {
            "expected_dimensions": 384,
            "all_dimensions_valid": dimensions_valid,
            "all_values_finite": finite_vectors,
            "average_vector_norm": round(fmean(vector_norms), 6),
            "minimum_vector_norm": round(min(vector_norms), 6),
            "maximum_vector_norm": round(max(vector_norms), 6),
        },
        "timings_seconds": {
            "extraction": round(extraction_seconds, 4),
            "chunking": round(chunking_seconds, 4),
            "preparation": round(preparation_seconds, 4),
            "embedding": round(embedding_seconds, 4),
            "total": round(
                extraction_seconds + chunking_seconds + preparation_seconds + embedding_seconds,
                4,
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=4), encoding="utf-8")

    print("\n--------- EMBEDDING EVALUATION SUMMARY ---------")
    print(f"Original chunks: {len(chunks)}")
    print(f"Prepared documents: {len(prepared_documents)}")
    print(f"Embedded documents: {len(embedded_documents)}")
    print(f"Maximum tokens: {max(token_counts)}")
    print(f"All within budget: {not over_budget}")
    print(f"All table rows preserved: {table_results['all_tables_preserved']}")
    print(f"Dimensions valid: {dimensions_valid}")
    print(f"Finite vectors: {finite_vectors}")
    print(f"Average vector norm: {fmean(vector_norms):.6f}")
    print(f"Embedding time: {embedding_seconds:.3f}s")
    print(f"\nResults saved to: {output_path}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate the complete embedding preparation pipeline.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_evaluation(args.pdf, args.output)


if __name__ == "__main__":
    main()
