import json
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

from rank_bm25 import BM25Okapi

TOP_K = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = PROJECT_ROOT / "data" / "retrieval_chunk_inventory.json"
DATASET_PATH = Path(__file__).resolve().parent / "retrieval_dataset.json"


def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError(f"{path.name} must contain a non-empty JSON list.")

    return data


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def load_corpus() -> tuple[list[str], list[str]]:
    inventory = load_json(INVENTORY_PATH)

    chunk_ids = []
    tokenized_documents = []

    for index, record in enumerate(inventory):
        chunk_id = record.get("embedding_id")
        text = record.get("text")

        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Inventory record {index} has an invalid embedding_id.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Inventory record {index} has empty text.")

        chunk_ids.append(chunk_id)
        tokenized_documents.append(tokenize(text))

    return chunk_ids, tokenized_documents


def evaluate_bm25() -> None:
    dataset = load_json(DATASET_PATH)
    chunk_ids, tokenized_documents = load_corpus()

    bm25 = BM25Okapi(tokenized_documents)

    query_results = []

    for index, item in enumerate(dataset, start=1):
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])
        tokenized_query = tokenize(query)

        start_time = perf_counter()
        scores = bm25.get_scores(tokenized_query)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda chunk_index: scores[chunk_index],
            reverse=True,
        )[:TOP_K]
        latency_ms = (perf_counter() - start_time) * 1000

        retrieved_ids = [chunk_ids[chunk_index] for chunk_index in ranked_indices]

        print(f"\nQuery {index:02d} [{item.get('category', 'uncategorized')}]")
        print(f"  {query}")

        for rank, chunk_index in enumerate(ranked_indices, start=1):
            is_relevant = chunk_ids[chunk_index] in relevant_ids
            score = scores[chunk_index]
            preview = " ".join(tokenized_documents[chunk_index][:35])
            print(f"  Rank {rank} | Score: {score:.4f} | Relevant: {is_relevant} | Chunk ID: {chunk_ids[chunk_index]}")
            print(f"    {preview}")

        first_relevant_rank = next(
            (rank for rank, chunk_id in enumerate(retrieved_ids, start=1) if chunk_id in relevant_ids),
            None,
        )
        query_results.append(
            {
                "query": query,
                "category": item.get("category", "uncategorized"),
                "hit": first_relevant_rank is not None,
                "reciprocal_rank": (1 / first_relevant_rank if first_relevant_rank is not None else 0.0),
                "first_relevant_rank": first_relevant_rank,
                "latency_ms": latency_ms,
            }
        )

    total_queries = len(query_results)
    hits = sum(result["hit"] for result in query_results)
    hit_rate = hits / total_queries
    mrr = mean(result["reciprocal_rank"] for result in query_results)
    average_latency = mean(result["latency_ms"] for result in query_results)

    print("\nBM25 RETRIEVAL EVALUATION")
    print("-" * 60)

    for index, result in enumerate(query_results, start=1):
        rank = result["first_relevant_rank"]
        rank_display = f"Rank {rank}" if rank is not None else "Not found"

        print(f"{index:02d}. [{result['category']}] {rank_display} | {result['latency_ms']:.2f} ms")
        print(f"    {result['query']}")

    print("\nAGGREGATE METRICS")
    print("-" * 60)
    print(f"Total queries:       {total_queries}")
    print(f"Corpus chunks:       {len(chunk_ids)}")
    print(f"Top K:               {TOP_K}")
    print(f"Hit Rate@{TOP_K}:        {hit_rate:.4f} ({hits}/{total_queries})")
    print(f"MRR@{TOP_K}:             {mrr:.4f}")
    print(f"Average latency:     {average_latency:.2f} ms")


if __name__ == "__main__":
    evaluate_bm25()
