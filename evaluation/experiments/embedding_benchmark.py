import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

from src.document_processing.chunker import DocumentChunker
from src.document_processing.extractor import PDFExtractor
from src.document_processing.models import DownloadResult
from src.embeddings.embedder import DocumentEmbedder
from src.schemas.paper import PaperMetadata

model_name = "BAAI/bge-small-en-v1.5"
Max_Sequence_Length = 512
Default_pdf = Path("data/papers/attention_is_all_you_need.pdf")
Result_path = Path("evaluation/metrics/embedding_benchmark.json")


def percentile_95(values: list[int]) -> int:
    ordered = sorted(values)
    return ordered[int(0.95 * (len(ordered) - 1))]


def run_benchmark(pdf_path: Path) -> dict:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path.resolve()}")

    print("\n1. Preparing PDF metadata...")
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    paper = PaperMetadata(
        source_provider="user_upload",
        title="Attention Is All You Need",
    )
    download_result = DownloadResult(
        paper_id=paper.paper_id,
        pdf_path=pdf_path.resolve(),
        file_size_bytes=pdf_path.stat().st_size,
        sha256=digest,
        was_cached=True,
    )

    print("\n2. Extracting PDF text...")
    start = time.perf_counter()
    document = PDFExtractor().extract(paper, download_result)
    extraction_seconds = time.perf_counter() - start
    print(f"Pages extracted: {document.page_count}")
    print(f"Extraction time: {extraction_seconds:.3f}s")

    print("\n3. Creating document chunks...")
    start = time.perf_counter()
    chunks = DocumentChunker().chunk_document(document)
    chunking_seconds = time.perf_counter() - start
    if not chunks:
        raise ValueError("No text chunks were generated from the PDF.")

    print(f"Chunks generated: {len(chunks)}")
    print(f"Chunking time: {chunking_seconds:.3f}s")

    print("\n4. Measuring token lengths...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    token_lengths = [
        len(tokenizer.encode(chunk.content, add_special_tokens=True))
        for chunk in chunks
    ]

    print(f"Average tokens: {statistics.fmean(token_lengths):.1f}")
    print(f"95th percentile: {percentile_95(token_lengths)}")
    print(f"Maximum tokens: {max(token_lengths)}")
    print(
        "Chunks at or above 512 tokens: "
        f"{sum(length >= Max_Sequence_Length for length in token_lengths)}"
    )

    print("\n5. Initializing the embedding model...")
    embedder = DocumentEmbedder(model_name=model_name, device="cpu")

    print("\n6. Measuring cold-start embedding performance...")
    start = time.perf_counter()
    embedded_chunks = embedder.embed_chunks(chunks)
    cold_batch_seconds = time.perf_counter() - start
    print(f"Cold batch time: {cold_batch_seconds:.3f}s")

    print("\n7. Measuring warm embedding performance...")
    warm_times = []
    for run_number in range(3):
        start = time.perf_counter()
        embedder.embed_chunks(chunks)
        elapsed = time.perf_counter() - start
        warm_times.append(elapsed)
        print(f"Run {run_number + 1}: {elapsed:.3f}s")
    warm_median = statistics.median(warm_times)

    print("\n8. Measuring query embedding latency...")
    query = "What is the attention mechanism proposed in this paper?"
    query_times = []
    for _ in range(5):
        start = time.perf_counter()
        query_vector = embedder.embed_query(query)
        query_times.append(time.perf_counter() - start)

    query_median = statistics.median(query_times)
    vector = embedded_chunks[0].embedding
    vector_norm = sum(value * value for value in vector) ** 0.5
    results = {
        "paper": paper.title,
        "pdf": pdf_path.name,
        "model": model_name,
        "device": "cpu",
        "dimensions": len(vector),
        "pages": document.page_count,
        "chunks": len(chunks),
        "token_statistics": {
            "average": round(statistics.fmean(token_lengths), 2),
            "p95": percentile_95(token_lengths),
            "maximum": max(token_lengths),
            "at_or_above_512": sum(length >= Max_Sequence_Length for length in token_lengths),
            "within_limit_percentage": round(
                100 * sum(length <= Max_Sequence_Length for length in token_lengths)
                / len(token_lengths), 2),
        },
        "timings_seconds": {
            "pdf_extraction": round(extraction_seconds, 4),
            "chunking": round(chunking_seconds, 4),
            "cold_embedding_batch": round(cold_batch_seconds, 4),
            "warm_embedding_runs": [round(value, 4) for value in warm_times],
            "warm_embedding_median": round(warm_median, 4),
            "average_warm_seconds_per_chunk": round(
                warm_median / len(chunks), 6
            ),
            "warm_chunks_per_second": round(len(chunks) / warm_median, 2),
            "query_embedding_median": round(query_median, 6),
        },
        "vector_validation": {
            "dimensions": len(vector),
            "l2_norm": round(vector_norm, 6),
            "finite_values": all(
                value == value
                and abs(value) != float("inf")
                for value in vector
            ),
        },
    }

    Result_path.parent.mkdir(parents=True, exist_ok=True)
    Result_path.write_text(json.dumps(results, indent=4), encoding="utf-8")

    print("\n------- BENCHMARK SUMMARY -------")
    print(json.dumps(results, indent=4))
    print(f"\nResults saved to: {Result_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Default_pdf,
        help="Path to the research paper PDF.",
    )
    args = parser.parse_args()
    run_benchmark(args.pdf)