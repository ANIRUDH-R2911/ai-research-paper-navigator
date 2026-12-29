import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.services.retrieval_service import RetrievalService

TOP_K = 5
DATASET_PATH = Path(__file__).resolve().parent / "retrieval_dataset.json"


def load_dataset() -> list[dict]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    for index, item in enumerate(dataset):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset entry {index} must be an object.")

        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"Dataset entry {index} has an invalid query.")

        relevant_ids = item.get("relevant_chunk_ids")
        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or not all(isinstance(chunk_id, str) for chunk_id in relevant_ids)
        ):
            raise ValueError(f"Dataset entry {index} must have non-empty relevant_chunk_ids.")

    return dataset


def evaluate_retrieval() -> None:
    dataset = load_dataset()
    retriever = RetrievalService()
    retriever.embedder.embed_query("retrieval evaluation warm-up")
    query_results = []

    for item in dataset:
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])
        start_time = perf_counter()
        retrieved = retriever.retrieve(query=query, top_k=TOP_K)
        latency_ms = (perf_counter() - start_time) * 1000
        retrieved_ids = [document.id for document, _ in retrieved if document.id is not None]

        for rank, (document, score) in enumerate(retrieved, start=1):
            is_relevant = document.id in relevant_ids
            text_preview = document.page_content[:250].replace("\n", " ")
            print(
                f"    Rank {rank} | "
                f"Score: {score:.4f} | "
                f"Relevant: {is_relevant} | "
                f"Section: {document.metadata.get('section')}"
            )
            print(f"        {text_preview}")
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

    print("\nDENSE RETRIEVAL EVALUATION")
    print("-" * 60)

    for index, result in enumerate(query_results, start=1):
        rank = result["first_relevant_rank"]
        rank_display = f"Rank {rank}" if rank is not None else "Not found"

        print(f"{index:02d}. [{result['category']}] {rank_display} | {result['latency_ms']:.2f} ms")
        print(f"    {result['query']}")

    print("\nAGGREGATE METRICS")
    print("-" * 60)
    print(f"Total queries:       {total_queries}")
    print(f"Top K:               {TOP_K}")
    print(f"Hit Rate@{TOP_K}:        {hit_rate:.4f} ({hits}/{total_queries})")
    print(f"MRR@{TOP_K}:             {mrr:.4f}")
    print(f"Average latency:     {average_latency:.2f} ms")


if __name__ == "__main__":
    evaluate_retrieval()
