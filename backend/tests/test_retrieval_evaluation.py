"""
backend/tests/test_retrieval_evaluation.py
Offline unit tests for the benchmark runner (dataset loading, result serialisation,
latency aggregation, failure handling, reproducibility).
No models, no database, no network required — all retrieval calls use stubs.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest

from evaluation.retrieval_metrics import all_metrics_at_k, macro_average, latency_stats


# ── Helpers mimicking runner behaviour ───────────────────────────────────────

def _run_single_query_metrics(retrieved_ids, relevant_chunks, k_values=(3, 5, 10)):
    return all_metrics_at_k(retrieved_ids, relevant_chunks, k_values=k_values)


class _StubService:
    """Minimal RetrieverService double for runner-level assertions."""

    def __init__(self, hits: List[str], fail_on: str | None = None) -> None:
        self._hits = hits
        self._fail_on = fail_on
        self.calls: List[Dict] = []

    async def search(self, query: str, top_k: int = 5, **kwargs) -> List:
        self.calls.append({"query": query, "top_k": top_k, "kwargs": kwargs})
        if self._fail_on and self._fail_on in query:
            raise RuntimeError("simulated query failure")
        from backend.tests._rag_w4_helpers import make_chunk, stub_hit
        return [
            stub_hit(make_chunk(cid), score=1.0 / (i + 1), rank=i + 1)
            for i, cid in enumerate(self._hits[:top_k])
        ]


SAMPLE_QUERIES = [
    {
        "query_id": "t01",
        "query": "What columns does artist have?",
        "category": "column_discovery",
        "relevant_chunks": [{"chunk_id": "schema_table_0ae5af94f466365f", "grade": 3}],
    },
    {
        "query_id": "t02",
        "query": "fail_on_this query",
        "category": "table_discovery",
        "relevant_chunks": [{"chunk_id": "schema_table_9393228bcf59ff89", "grade": 2}],
    },
]


class TestDatasetLoading:
    def test_load_benchmark_file(self):
        from evaluation.run_retrieval_benchmark import load_dataset, DATASET_PATH
        queries = load_dataset(DATASET_PATH)
        assert isinstance(queries, list)
        assert len(queries) >= 30

    def test_load_missing_file_raises(self):
        from evaluation.run_retrieval_benchmark import load_dataset
        with pytest.raises(FileNotFoundError):
            load_dataset(Path("/nonexistent/path.json"))

    def test_load_empty_file_raises(self, tmp_path):
        from evaluation.run_retrieval_benchmark import load_dataset
        p = tmp_path / "empty.json"
        p.write_text('{"queries": []}', encoding="utf-8")
        with pytest.raises(ValueError):
            load_dataset(p)


class TestStrategySelection:
    def test_valid_strategy_string_accepted(self):
        from backend.src.rag.factory import build_retriever
        from backend.src.rag.schemas import RetrievalStrategy
        svc = build_retriever("faiss_minilm")
        assert svc.strategy is RetrievalStrategy.FAISS_MINILM

    def test_unknown_strategy_rejected(self):
        from backend.src.rag.factory import UnknownStrategyError, build_retriever
        with pytest.raises(UnknownStrategyError):
            build_retriever("bad_strategy")


class TestResultSerialisation:
    def test_metrics_round_trip_as_json(self):
        metrics = all_metrics_at_k(
            ["schema_table_0ae5af94f466365f"],
            [{"chunk_id": "schema_table_0ae5af94f466365f", "grade": 3}],
            k_values=(3, 5),
        )
        s = json.dumps(metrics)
        restored = json.loads(s)
        assert all(isinstance(v, float) for v in restored.values())

    def test_save_json_creates_file(self, tmp_path):
        from evaluation.run_retrieval_benchmark import save_json
        path = tmp_path / "out.json"
        save_json({"strategy": "test", "results": []}, path)
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["strategy"] == "test"

    def test_save_csv_creates_file(self, tmp_path):
        from evaluation.run_retrieval_benchmark import save_csv
        path = tmp_path / "out.csv"
        sr = [{"strategy": "faiss_minilm", "status": "skipped", "notes": []}]
        save_csv(sr, path, k_values=(3, 5))
        assert path.exists()
        content = path.read_text()
        assert "faiss_minilm" in content


class TestLatencyAggregation:
    def test_aggregation_across_multiple_queries(self):
        lats = [10.0, 20.0, 30.0, 40.0, 50.0]
        s = latency_stats(lats)
        assert s["count"] == 5
        assert s["mean_ms"] == pytest.approx(30.0)

    def test_zero_queries_produces_null_stats(self):
        s = latency_stats([])
        assert s["count"] == 0
        assert s["mean_ms"] is None


class TestFailureReporting:
    def test_query_failure_captured_not_silenced(self):
        """Runner must record failures, not silently exclude them."""
        service = _StubService(
            hits=["schema_table_0ae5af94f466365f"],
            fail_on="fail_on_this",
        )
        failures = []

        async def _run():
            from evaluation.run_retrieval_benchmark import run_query
            for q in SAMPLE_QUERIES:
                ids, lat, err = await run_query(service, q["query"], top_k=5)
                if err:
                    failures.append({"query_id": q["query_id"], "error": err})

        asyncio.run(_run())
        assert len(failures) == 1
        assert failures[0]["query_id"] == "t02"
        assert "RuntimeError" in failures[0]["error"]

    def test_failed_query_not_included_in_metrics(self):
        service = _StubService(
            hits=["schema_table_0ae5af94f466365f"],
            fail_on="fail_on_this",
        )
        per_query = []
        failures = []

        async def _run():
            from evaluation.run_retrieval_benchmark import run_query
            for q in SAMPLE_QUERIES:
                ids, lat, err = await run_query(service, q["query"], top_k=5)
                if err:
                    failures.append(q["query_id"])
                    continue
                m = all_metrics_at_k(ids, q["relevant_chunks"], k_values=(3, 5))
                per_query.append(m)

        asyncio.run(_run())
        assert len(per_query) == 1
        assert len(failures) == 1


class TestReproducibility:
    def test_same_query_produces_same_metrics_twice(self):
        relevant = [{"chunk_id": "schema_table_0ae5af94f466365f", "grade": 3}]
        m1 = all_metrics_at_k(
            ["schema_table_0ae5af94f466365f", "x", "y"], relevant, k_values=(3, 5)
        )
        m2 = all_metrics_at_k(
            ["schema_table_0ae5af94f466365f", "x", "y"], relevant, k_values=(3, 5)
        )
        assert m1 == m2

    def test_macro_average_order_independent(self):
        m1 = {"recall@3": 0.5, "mrr": 0.4}
        m2 = {"recall@3": 1.0, "mrr": 0.8}
        avg_ab = macro_average([m1, m2])
        avg_ba = macro_average([m2, m1])
        assert avg_ab == avg_ba
