import json
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.services.retrieval_service import RetrievalService

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "evaluation" / "experiments" / "retrieval_dataset.json"
INVENTORY_PATH = PROJECT_ROOT / "data" / "retrieval_chunk_inventory.json"

DENSE_CANDIDATE_K = 20
BM25_CANDIDATE_K = 20
FINAL_K = 5
RRF_K = 60


def load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_inventory() -> list[dict]:
    inventory = load_json(INVENTORY_PATH)
    if not isinstance(inventory, list):
        raise ValueError("Chunk inventory must contain a JSON list.")
    return inventory


def load_dataset() -> list[dict]:
    dataset = load_json(DATASET_PATH)
    if not isinstance(dataset, list):
        raise ValueError("Retrieval dataset must contain a JSON list.")
    return dataset


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def build_bm25_index(inventory: list[dict]) -> tuple[BM25Okapi, list[dict]]:
    valid_records = [record for record in inventory if record.get("embedding_id") and record.get("text")]
    if not valid_records:
        raise ValueError("No valid records available for BM25 indexing.")

    tokenized_corpus = [tokenize(record["text"]) for record in valid_records]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, valid_records


def reciprocal_rank_fusion(dense_ranking: list[str], bm25_ranking: list[str], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in (dense_ranking, bm25_ranking):
        for rank, embedding_id in enumerate(ranking, start=1):
            scores[embedding_id] = scores.get(embedding_id, 0.0) + (1.0 / (k + rank))

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def retrieve_bm25(query: str, bm25: BM25Okapi, records: list[dict]) -> list[str]:
    scores = bm25.get_scores(tokenize(query))
    ranked_indices = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    return [records[index]["embedding_id"] for index in ranked_indices[:BM25_CANDIDATE_K]]


def retrieve_dense(query: str, retrieval_service: RetrievalService) -> list[str]:
    results = retrieval_service.retrieve(query, top_k=DENSE_CANDIDATE_K)
    return [document.id for document, _score in results]


def calculate_metrics(results: list[dict]) -> tuple[float, float]:
    if not results:
        return 0.0, 0.0

    hits = 0
    reciprocal_ranks = []
    for result in results:
        relevant_ids = set(result["relevant_chunk_ids"])
        retrieved_ids = result["retrieved_ids"][:FINAL_K]
        relevant_rank = next(
            (rank for rank, embedding_id in enumerate(retrieved_ids, start=1) if embedding_id in relevant_ids),
            None,
        )
        if relevant_rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / relevant_rank)
        else:
            reciprocal_ranks.append(0.0)

    hit_rate = hits / len(results)
    mrr = sum(reciprocal_ranks) / len(results)
    return hit_rate, mrr


def main() -> None:
    inventory = load_inventory()
    dataset = load_dataset()
    bm25, bm25_records = build_bm25_index(inventory)
    retrieval_service = RetrievalService()
    evaluation_results = []
    total_latency_ms = 0.0

    print("\nRRF HYBRID RETRIEVAL EVALUATION")
    print("-" * 65)
    print(f"Inventory records:       {len(inventory)}")
    print(f"BM25 indexed records:    {len(bm25_records)}")
    print(f"Evaluation queries:      {len(dataset)}")
    print(f"Dense candidate depth:   {DENSE_CANDIDATE_K}")
    print(f"BM25 candidate depth:    {BM25_CANDIDATE_K}")
    print(f"Final result depth:      {FINAL_K}")
    print(f"RRF constant:            {RRF_K}")
    print("-" * 65)

    for query_number, item in enumerate(dataset, start=1):
        query = item["query"]
        relevant_ids = set(item["relevant_chunk_ids"])
        start_time = time.perf_counter()
        dense_ranking = retrieve_dense(query, retrieval_service)
        bm25_ranking = retrieve_bm25(query, bm25, bm25_records)
        fused_ranking = reciprocal_rank_fusion(dense_ranking, bm25_ranking)

        latency_ms = (time.perf_counter() - start_time) * 1000
        total_latency_ms += latency_ms

        final_ranking = fused_ranking[:FINAL_K]
        retrieved_ids = [embedding_id for embedding_id, _score in final_ranking]

        relevant_rank = next(
            (rank for rank, embedding_id in enumerate(retrieved_ids, start=1) if embedding_id in relevant_ids),
            None,
        )
        evaluation_results.append(
            {
                "query": query,
                "relevant_chunk_ids": list(relevant_ids),
                "retrieved_ids": retrieved_ids,
            }
        )
        print(f"\nQuery {query_number}: {query}")
        print(f"Relevant IDs: {len(relevant_ids)}")
        print(f"Dense candidates: {len(dense_ranking)}")
        print(f"BM25 candidates: {len(bm25_ranking)}")
        print("Final RRF ranking:")

        for rank, (embedding_id, score) in enumerate(final_ranking, start=1):
            is_relevant = embedding_id in relevant_ids
            marker = "RELEVANT" if is_relevant else ""
            print(f"  {rank}. {embedding_id} | RRF={score:.6f} | {marker}")

        if relevant_rank is None:
            print("First relevant result: Not found in top 5")
        else:
            print(f"First relevant result: Rank {relevant_rank}")

        print(f"Query latency: {latency_ms:.2f} ms")

    hit_rate, mrr = calculate_metrics(evaluation_results)
    average_latency = total_latency_ms / len(dataset)

    print("\n" + "-" * 65)
    print("FINAL RRF RESULTS")
    print("-" * 65)
    print(f"Hit Rate@{FINAL_K}:       {hit_rate:.4f}")
    print(f"MRR@{FINAL_K}:            {mrr:.4f}")
    print(f"Average latency:         {average_latency:.2f} ms")
    print("-" * 65)
    print("\nLatency includes dense retrieval, BM25 scoring, and fusion.")
    print("One-time BM25 index construction is excluded.")


if __name__ == "__main__":
    main()
