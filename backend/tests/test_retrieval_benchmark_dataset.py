"""
backend/tests/test_retrieval_benchmark_dataset.py
Validates the benchmark dataset against the actual Stage 6 corpus.
No models, no database, no network required.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.src.rag.corpus import Corpus, default_corpus_dir

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation" / "datasets" / "retrieval_benchmark.json"
)
VALID_CATEGORIES = {
    "table_discovery", "column_discovery", "primary_key_relationship",
    "foreign_key_relationship", "join_path_discovery", "composite_key_understanding",
    "business_terminology", "sql_example_retrieval", "multi_table_analytical",
    "ambiguous_related_terminology", "metadata_filter_test",
}
VALID_GRADES = {0, 1, 2, 3}


@pytest.fixture(scope="module")
def dataset():
    return json.loads(DATASET_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corpus_chunk_ids():
    corpus = Corpus.load(default_corpus_dir())
    return {c.chunk_id for c in corpus.chunks}


@pytest.fixture(scope="module")
def queries(dataset):
    return dataset["queries"]


class TestDatasetStructure:
    def test_file_exists(self):
        assert DATASET_PATH.exists()

    def test_has_queries_key(self, dataset):
        assert "queries" in dataset

    def test_query_count_range(self, queries):
        assert 30 <= len(queries) <= 50

    def test_every_query_has_required_fields(self, queries):
        for q in queries:
            assert "query_id" in q, f"Missing query_id in {q}"
            assert "query" in q, f"Missing query in {q}"
            assert "category" in q, f"Missing category in {q}"
            assert "relevant_chunks" in q, f"Missing relevant_chunks in {q}"


class TestQueryUniqueness:
    def test_unique_query_ids(self, queries):
        ids = [q["query_id"] for q in queries]
        assert len(ids) == len(set(ids)), f"Duplicate query IDs: {[i for i in ids if ids.count(i)>1]}"

    def test_no_blank_queries(self, queries):
        for q in queries:
            assert q["query"].strip(), f"Blank query in {q['query_id']}"


class TestRelevanceAnnotations:
    def test_every_query_has_at_least_one_relevant_chunk(self, queries):
        for q in queries:
            assert q["relevant_chunks"], f"No relevant chunks for {q['query_id']}"

    def test_all_grades_valid(self, queries):
        for q in queries:
            for rc in q["relevant_chunks"]:
                grade = rc.get("grade", 1)
                assert grade in VALID_GRADES, \
                    f"Invalid grade {grade} in {q['query_id']}: {rc['chunk_id']}"

    def test_all_chunk_ids_grounded_in_corpus(self, queries, corpus_chunk_ids):
        missing = []
        for q in queries:
            for rc in q["relevant_chunks"]:
                if rc["chunk_id"] not in corpus_chunk_ids:
                    missing.append((q["query_id"], rc["chunk_id"]))
        assert not missing, f"Chunk IDs not in corpus: {missing}"

    def test_no_duplicate_chunk_ids_per_query(self, queries):
        for q in queries:
            ids = [rc["chunk_id"] for rc in q["relevant_chunks"]]
            assert len(ids) == len(set(ids)), \
                f"Duplicate chunk IDs in query {q['query_id']}: {ids}"


class TestCategories:
    def test_all_categories_valid(self, queries):
        for q in queries:
            assert q["category"] in VALID_CATEGORIES, \
                f"Unknown category '{q['category']}' in {q['query_id']}"

    def test_category_diversity(self, queries):
        present = {q["category"] for q in queries}
        assert len(present) >= 7, f"Insufficient category diversity: {present}"

    def test_has_metadata_filter_test_queries(self, queries):
        mf = [q for q in queries if q.get("category") == "metadata_filter_test"]
        assert len(mf) >= 2

    def test_metadata_filter_queries_have_filter_case(self, queries):
        for q in queries:
            if q.get("category") == "metadata_filter_test":
                assert "metadata_filter_case" in q, \
                    f"metadata_filter_test query {q['query_id']} missing metadata_filter_case"


class TestCorpusCoverage:
    def test_all_11_tables_referenced(self, queries, corpus_chunk_ids):
        from backend.src.rag.corpus import CHINOOK_TABLES

        referenced_tables = set()
        # Find which corpus tables appear in relevant chunk IDs across queries.
        from backend.src.rag.corpus import Corpus
        corpus = Corpus.load(default_corpus_dir())
        schema_chunks = {c.chunk_id: c.doc_id for c in corpus.chunks
                         if c.doc_type.value == "schema_table"}
        all_rel_ids = {rc["chunk_id"] for q in queries for rc in q["relevant_chunks"]}
        for cid, table in schema_chunks.items():
            if cid in all_rel_ids:
                referenced_tables.add(table)
        missing = CHINOOK_TABLES - referenced_tables
        assert not missing, f"Tables not covered by any benchmark query: {missing}"
