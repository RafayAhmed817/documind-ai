from types import SimpleNamespace

import pytest

from app.evaluation import (
    evaluate_retrieval,
    precision_at_k,
    random_baseline,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_counts_every_chunk():
    assert precision_at_k([2], [2, 2, 5, 6], k=4) == 0.5


def test_precision_none_relevant():
    assert precision_at_k([2], [5, 6, 7, 8], k=4) == 0.0


def test_recall_all_found():
    assert recall_at_k([2, 3], [1, 2, 3, 5], k=4) == 1.0


def test_recall_only_looks_at_top_k():
    assert recall_at_k([2], [5, 6, 7, 2], k=3) == 0.0


def test_recall_rejects_empty_expected():
    with pytest.raises(ValueError):
        recall_at_k([], [1, 2], k=2)


def test_reciprocal_rank():
    assert reciprocal_rank([2], [5, 2, 2, 6]) == 0.5
    assert reciprocal_rank([2], [5, 6]) == 0.0


class FakeRAG:
    def __init__(self, pages):
        self.pages = pages

    def retrieve(self, question, document_id, k):
        return [SimpleNamespace(metadata={"page": p}) for p in self.pages[:k]]


def test_evaluate_retrieval_averages():
    dataset = [{"question": "q1", "expected_pages": [2]},
               {"question": "q2", "expected_pages": [9]}]
    report = evaluate_retrieval(FakeRAG([2, 5, 6, 7]), "doc", dataset, k=4)
    assert report["recall_at_k"] == 0.5
    assert report["hit_rate"] == 0.5
    assert report["mrr"] == 0.5
    assert report["precision_at_k"] == 0.125


def test_random_baseline_is_deterministic():
    pages = [1, 2, 3, 4, 5, 6]
    dataset = [{"question": "q", "expected_pages": [2]}]
    assert random_baseline(pages, dataset) == random_baseline(pages, dataset)


def test_random_baseline_reports_all_metrics():
    dataset = [{"question": "q", "expected_pages": [2]}]
    baseline = random_baseline([2, 2, 2], dataset, k=1)
    assert baseline == {"precision_at_k": 1.0, "recall_at_k": 1.0, "hit_rate": 1.0, "mrr": 1.0}
