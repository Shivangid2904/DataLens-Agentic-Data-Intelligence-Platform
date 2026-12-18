"""
backend/tests/test_retrieval_metrics.py
Offline unit tests for evaluation/retrieval_metrics.py.
All examples are manually verifiable; no embedding models or database required.
"""
from __future__ import annotations

import math
import pytest
from evaluation.retrieval_metrics import (
    all_metrics_at_k,
    hit_rate_at_k,
    latency_stats,
    macro_average,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

RELEVANT = [
    {"chunk_id": "a", "grade": 3},
    {"chunk_id": "b", "grade": 2},
    {"chunk_id": "c", "grade": 1},
]
# retrieved: a=rank1 (rel), x=rank2 (irrel), b=rank3 (rel)
RETRIEVED_1 = ["a", "x", "b"]
# retrieved: nothing relevant
RETRIEVED_NONE = ["x", "y", "z"]


class TestRecallAtK:
    def test_all_in_top3(self):
        retrieved = ["a", "b", "c", "x"]
        assert recall_at_k(retrieved, RELEVANT, k=3) == pytest.approx(1.0)

    def test_partial_recall(self):
        # a and b in top3, c missing → 2/3
        retrieved = ["a", "b", "x"]
        assert recall_at_k(retrieved, RELEVANT, k=3) == pytest.approx(2 / 3)

    def test_nothing_retrieved(self):
        assert recall_at_k([], RELEVANT, k=5) == pytest.approx(0.0)

    def test_empty_relevant_returns_1(self):
        assert recall_at_k(["a", "b"], [], k=5) == pytest.approx(1.0)

    def test_no_relevant_in_top_k(self):
        assert recall_at_k(RETRIEVED_NONE, RELEVANT, k=3) == pytest.approx(0.0)

    def test_k1_first_is_relevant(self):
        assert recall_at_k(["a", "b"], RELEVANT, k=1) == pytest.approx(1 / 3)

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            recall_at_k(["a"], RELEVANT, k=0)

    def test_duplicate_retrieved_ids_counted_once(self):
        # a repeated at rank1 and rank2: still only 1 unique hit
        retrieved = ["a", "a", "b"]
        result = recall_at_k(retrieved, RELEVANT, k=3)
        assert result == pytest.approx(2 / 3)


class TestPrecisionAtK:
    def test_all_relevant(self):
        assert precision_at_k(["a", "b", "c"], RELEVANT, k=3) == pytest.approx(1.0)

    def test_half_relevant(self):
        # a=rel, x=irrel → 1/2
        assert precision_at_k(["a", "x"], RELEVANT, k=2) == pytest.approx(0.5)

    def test_nothing_retrieved(self):
        assert precision_at_k([], RELEVANT, k=5) == pytest.approx(0.0)

    def test_none_relevant(self):
        assert precision_at_k(RETRIEVED_NONE, RELEVANT, k=3) == pytest.approx(0.0)

    def test_k_larger_than_retrieved(self):
        # top k=5 but only 3 items; definition: relevant/k not relevant/|retrieved|
        retrieved = ["a", "b", "x"]
        assert precision_at_k(retrieved, RELEVANT, k=5) == pytest.approx(2 / 5)

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            precision_at_k(["a"], RELEVANT, k=0)


class TestHitRateAtK:
    def test_first_hit_at_rank1(self):
        assert hit_rate_at_k(["a", "x", "y"], RELEVANT, k=1) == 1.0

    def test_hit_at_k5(self):
        assert hit_rate_at_k(["x", "x", "x", "x", "a"], RELEVANT, k=5) == 1.0

    def test_no_hit(self):
        assert hit_rate_at_k(RETRIEVED_NONE, RELEVANT, k=3) == 0.0

    def test_empty_relevant_returns_1(self):
        assert hit_rate_at_k(["x"], [], k=3) == 1.0

    def test_hit_just_beyond_k(self):
        assert hit_rate_at_k(["x", "x", "a"], RELEVANT, k=2) == 0.0


class TestMRR:
    def test_first_relevant_at_rank1(self):
        assert mrr(["a", "x", "b"], RELEVANT) == pytest.approx(1.0)

    def test_first_relevant_at_rank2(self):
        assert mrr(["x", "a", "b"], RELEVANT) == pytest.approx(0.5)

    def test_first_relevant_at_rank3(self):
        assert mrr(["x", "y", "a"], RELEVANT) == pytest.approx(1 / 3)

    def test_no_relevant_found(self):
        assert mrr(RETRIEVED_NONE, RELEVANT) == pytest.approx(0.0)

    def test_relevant_beyond_max_k(self):
        assert mrr(["x", "y", "a"], RELEVANT, max_k=2) == pytest.approx(0.0)

    def test_empty_retrieved(self):
        assert mrr([], RELEVANT) == pytest.approx(0.0)

    def test_invalid_max_k(self):
        with pytest.raises(ValueError):
            mrr(["a"], RELEVANT, max_k=0)


class TestNDCGAtK:
    def test_perfect_ranking_graded(self):
        # ideal: [3,2,1] in correct order
        retrieved = ["a", "b", "c"]
        assert ndcg_at_k(retrieved, RELEVANT, k=3) == pytest.approx(1.0)

    def test_reversed_ranking(self):
        retrieved = ["c", "b", "a"]  # grade order: 1,2,3 (worst first)
        perfect = ndcg_at_k(["a", "b", "c"], RELEVANT, k=3)
        suboptimal = ndcg_at_k(retrieved, RELEVANT, k=3)
        assert suboptimal < perfect

    def test_irrelevant_only(self):
        assert ndcg_at_k(RETRIEVED_NONE, RELEVANT, k=3) == pytest.approx(0.0)

    def test_all_zero_grades(self):
        zero_rel = [{"chunk_id": "a", "grade": 0}]
        assert ndcg_at_k(["a"], zero_rel, k=1) == pytest.approx(0.0)

    def test_binary_grades_match_expected(self):
        # With binary grades: single hit at rank 1 → DCG = (2^1-1)/log2(2) = 1 → nDCG=1
        binary = [{"chunk_id": "a", "grade": 1}]
        assert ndcg_at_k(["a", "x"], binary, k=2) == pytest.approx(1.0)

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            ndcg_at_k(["a"], RELEVANT, k=0)

    def test_k_larger_than_relevant(self):
        retrieved = ["a", "b", "c", "x", "y"]
        result = ndcg_at_k(retrieved, RELEVANT, k=10)
        assert 0.0 <= result <= 1.0

    def test_empty_retrieved(self):
        assert ndcg_at_k([], RELEVANT, k=5) == pytest.approx(0.0)


class TestAllMetricsAtK:
    def test_keys_present(self):
        m = all_metrics_at_k(["a"], RELEVANT, k_values=(1, 3, 5))
        for name in ("recall@1", "recall@3", "recall@5",
                     "precision@1", "precision@3", "precision@5",
                     "hit_rate@1", "hit_rate@3", "hit_rate@5",
                     "ndcg@1", "ndcg@3", "ndcg@5", "mrr"):
            assert name in m

    def test_values_in_range(self):
        m = all_metrics_at_k(RETRIEVED_1, RELEVANT, k_values=(1, 3, 5, 10))
        for v in m.values():
            assert 0.0 <= v <= 1.0

    def test_invalid_k_raises(self):
        with pytest.raises(ValueError):
            all_metrics_at_k(["a"], RELEVANT, k_values=(0, 3))


class TestMacroAverage:
    def test_averages_correctly(self):
        m1 = {"recall@3": 0.5, "mrr": 0.4}
        m2 = {"recall@3": 1.0, "mrr": 0.8}
        avg = macro_average([m1, m2])
        assert avg["recall@3"] == pytest.approx(0.75)
        assert avg["mrr"] == pytest.approx(0.6)

    def test_empty_input(self):
        assert macro_average([]) == {}

    def test_single_query(self):
        m = {"recall@3": 0.75}
        avg = macro_average([m])
        assert avg["recall@3"] == pytest.approx(0.75)


class TestLatencyStats:
    def test_known_values(self):
        s = latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        assert s["count"] == 5
        assert s["mean_ms"] == pytest.approx(30.0)
        assert s["min_ms"] == pytest.approx(10.0)
        assert s["max_ms"] == pytest.approx(50.0)

    def test_empty_returns_none_values(self):
        s = latency_stats([])
        assert s["count"] == 0
        assert s["mean_ms"] is None

    def test_p95_qualified_for_small_sample(self):
        s = latency_stats([1.0, 2.0, 3.0])
        assert s["p95_qualified"] is not None
        assert "sample" in s["p95_qualified"]

    def test_p95_unqualified_for_large_sample(self):
        s = latency_stats([float(i) for i in range(1, 25)])
        assert s["p95_qualified"] is None
