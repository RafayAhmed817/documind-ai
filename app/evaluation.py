"""Retrieval evaluation: precision@k, recall@k, hit rate, MRR and a random baseline.

Relevance is judged at page level: a retrieved chunk is relevant when it comes
from one of the pages listed in the dataset's `expected_pages`.
"""
import random
from typing import Any


def precision_at_k(expected_pages: list[int], retrieved_pages: list[int], k: int) -> float:
    """Share of the top-k chunks that come from a relevant page (each chunk counted)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    relevant = set(expected_pages)
    hits = sum(1 for page in retrieved_pages[:k] if page in relevant)
    return hits / k


def recall_at_k(expected_pages: list[int], retrieved_pages: list[int], k: int) -> float:
    """Share of the relevant pages that appear in the top-k chunks."""
    if not expected_pages:
        raise ValueError("Expected pages cannot be empty")
    relevant = set(expected_pages)
    found = relevant.intersection(retrieved_pages[:k])
    return len(found) / len(relevant)


def reciprocal_rank(expected_pages: list[int], retrieved_pages: list[int]) -> float:
    """1 / rank of the first relevant chunk, or 0 if none is relevant."""
    relevant = set(expected_pages)
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant:
            return 1 / rank
    return 0.0


def _average(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def evaluate_retrieval(rag: Any, document_id: str, dataset: list[dict], k: int = 4) -> dict:
    if not dataset:
        raise ValueError("Evaluation dataset cannot be empty")
    if k < 1:
        raise ValueError("k must be at least 1")

    results = []
    for item in dataset:
        expected = item["expected_pages"]
        matches = rag.retrieve(question=item["question"], document_id=document_id, k=k)
        retrieved = [chunk.metadata["page"] for chunk in matches]
        recall = recall_at_k(expected, retrieved, k)

        results.append({
            "question": item["question"],
            "expected_pages": expected,
            "retrieved_pages": retrieved,
            "precision": precision_at_k(expected, retrieved, k),
            "recall": recall,
            "hit": 1.0 if recall > 0 else 0.0,
            "reciprocal_rank": reciprocal_rank(expected, retrieved[:k]),
        })

    return {
        "document_id": document_id,
        "k": k,
        "total_questions": len(results),
        "precision_at_k": _average(results, "precision"),
        "recall_at_k": _average(results, "recall"),
        "hit_rate": _average(results, "hit"),
        "mrr": _average(results, "reciprocal_rank"),
        "results": results,
    }


def random_baseline(all_chunk_pages: list[int], dataset: list[dict], k: int = 4,
                    trials: int = 200, seed: int = 42) -> dict:
    """Scores you would get by picking k chunks at random. Real retrieval must beat this."""
    if not all_chunk_pages:
        raise ValueError("Document has no chunks")
    rng = random.Random(seed)
    k = min(k, len(all_chunk_pages))
    scores = []
    for _ in range(trials):
        for item in dataset:
            expected = item["expected_pages"]
            picked = rng.sample(all_chunk_pages, k)
            recall = recall_at_k(expected, picked, k)
            scores.append({
                "precision": precision_at_k(expected, picked, k),
                "recall": recall,
                "hit": 1.0 if recall > 0 else 0.0,
                "reciprocal_rank": reciprocal_rank(expected, picked),
            })
    return {
        "precision_at_k": _average(scores, "precision"),
        "recall_at_k": _average(scores, "recall"),
        "hit_rate": _average(scores, "hit"),
        "mrr": _average(scores, "reciprocal_rank"),
    }
