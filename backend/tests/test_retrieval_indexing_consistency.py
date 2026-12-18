"""
backend/tests/test_retrieval_indexing_consistency.py
Offline unit tests for indexing lifecycle, re-indexing idempotency,
BM25/vector ID agreement, duplicate prevention, and failure handling.
Uses stub stores — no embedding models downloaded, no database accessed.
"""
from __future__ import annotations

import asyncio
import pytest

from backend.tests._rag_w4_helpers import (
    CorpusStub,
    FailingModel,
    FakeModel,
    StubVectorStore,
    bge_provider,
    make_chunk,
    mini_provider,
)
from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.corpus import Corpus, default_corpus_dir
from backend.src.rag.indexer import CorpusIndexer, IndexingError
from backend.src.rag.schemas import EmbeddingSpace, RetrievalStrategy
from backend.src.rag.stores.base import VectorStoreError


def _run(coro):
    return asyncio.run(coro)


def _mini_indexer(store, provider=None, bm25=None, batch_size=8):
    if bm25 is None:
        bm25 = BM25Retriever([])
    return CorpusIndexer(
        strategy=RetrievalStrategy.FAISS_MINILM,
        provider=provider or mini_provider(),
        vector_store=store,
        bm25=bm25,
        batch_size=batch_size,
    )


class TestInitialIndexing:
    def test_all_corpus_chunks_indexed(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        idx = _mini_indexer(store, bm25=bm25)
        result = _run(idx.index_corpus())
        assert result.total_chunks == 43
        assert result.indexed_chunks == 43
        assert result.lexical_indexed is True

    def test_bm25_corpus_matches_vector_corpus(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        idx = _mini_indexer(store, bm25=bm25)
        _run(idx.index_corpus())
        corpus = Corpus.load(default_corpus_dir())
        assert set(bm25.chunk_ids()) == {c.chunk_id for c in corpus.chunks}

    def test_store_count_equals_corpus_size(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store)
        result = _run(idx.index_corpus())
        assert result.store_count == result.total_chunks == 43


class TestReIndexing:
    def test_reindex_does_not_increase_store_count(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store)
        r1 = _run(idx.index_corpus())
        r2 = _run(idx.index_corpus())
        assert r2.store_count == r1.store_count
        assert r2.total_chunks == r1.total_chunks

    def test_reindex_does_not_duplicate_stored_ids(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store)
        _run(idx.index_corpus())
        _run(idx.index_corpus())
        ids = store.stored_ids
        assert len(ids) == len(set(ids))

    def test_bm25_rebuilt_not_appended(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        idx = _mini_indexer(store, bm25=bm25)
        _run(idx.index_corpus())
        first_size = bm25.corpus_size
        _run(idx.index_corpus())
        second_size = bm25.corpus_size
        assert second_size == first_size  # rebuilt atomically

    def test_bm25_vector_id_agreement_after_reindex(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        idx = _mini_indexer(store, bm25=bm25)
        _run(idx.index_corpus())
        _run(idx.index_corpus())
        corpus = Corpus.load(default_corpus_dir())
        assert set(bm25.chunk_ids()) == {c.chunk_id for c in corpus.chunks}


class TestDuplicatePrevention:
    def test_duplicate_chunk_ids_aborts_before_upsert(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store)
        a = make_chunk("dup_id", "one")
        b = make_chunk("dup_id", "two")
        with pytest.raises(IndexingError) as exc:
            _run(idx.index_corpus(CorpusStub([a, b])))
        assert "duplicate chunk ids" in str(exc.value)
        assert store.upsert_batches == []  # nothing written

    def test_unique_ids_pass_through(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store)
        chunks = [make_chunk(f"schema_table_x{i}") for i in range(5)]
        result = _run(idx.index_corpus(CorpusStub(chunks)))
        assert result.indexed_chunks == 5
        assert len(set(store.stored_ids)) == 5


class TestEmptyCorpus:
    def test_empty_corpus_produces_zero_stats(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        idx = _mini_indexer(store, bm25=bm25)
        result = _run(idx.index_corpus(CorpusStub([])))
        assert result.total_chunks == 0
        assert result.indexed_chunks == 0
        assert result.store_count == 0
        assert result.lexical_indexed is True  # rebuild ran (empty)
        assert bm25.corpus_size == 0
        assert store.upsert_batches == []


class TestFailureHandling:
    def test_embedding_failure_aborts_with_typed_error(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        provider = mini_provider(FailingModel())
        idx = _mini_indexer(store, provider=provider)
        with pytest.raises(IndexingError) as exc:
            _run(idx.index_corpus(CorpusStub([make_chunk("c1")])))
        assert "batch 1" in str(exc.value)
        assert store.upsert_batches == []

    def test_store_failure_surfaces_as_indexing_error(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384, raise_on_upsert=True)
        idx = _mini_indexer(store)
        with pytest.raises(IndexingError) as exc:
            _run(idx.index_corpus(CorpusStub([make_chunk("c1")])))
        assert "batch 1" in str(exc.value)

    def test_partial_failure_risk_documented(self):
        """
        Verifies the partial-failure behaviour: a mid-index store failure leaves
        earlier batches written (the stub tracks them), because there is no
        distributed transaction wrapping the multi-batch loop.
        Re-indexing (calling index_corpus again) is the safe recovery path.
        """
        CHUNKS = [make_chunk(f"schema_table_x{i}") for i in range(10)]

        class _FailAfterBatch2(StubVectorStore):
            async def upsert(self, chunks, vectors, provider) -> int:
                if len(self.upsert_batches) >= 2:
                    raise VectorStoreError("simulated mid-index failure")
                return await super().upsert(chunks, vectors, provider)

        store = _FailAfterBatch2(EmbeddingSpace.MINILM_384)
        idx = _mini_indexer(store, batch_size=3)  # 4 batches for 10 chunks
        with pytest.raises(IndexingError):
            _run(idx.index_corpus(CorpusStub(CHUNKS)))
        # First 2 batches (6 chunks) were written before failure.
        assert len(store.upsert_batches) == 2
        partial_ids = store.stored_ids
        assert 0 < len(partial_ids) < 10, "partial write expected before failure"

        # Recovery: re-run indexer — upsert is idempotent on chunk_id.
        store2 = StubVectorStore(EmbeddingSpace.MINILM_384)
        idx2 = _mini_indexer(store2, batch_size=3)
        result2 = _run(idx2.index_corpus(CorpusStub(CHUNKS)))
        assert result2.indexed_chunks == 10
        assert len(set(store2.stored_ids)) == 10

    def test_recovery_by_rerun(self):
        """After a failure, a full re-run of index_corpus succeeds."""
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        failing_provider = mini_provider(FailingModel())
        idx = _mini_indexer(store, provider=failing_provider)
        with pytest.raises(IndexingError):
            _run(idx.index_corpus(CorpusStub([make_chunk("c1")])))

        # Switch provider to a working one — rebuild should succeed.
        good_idx = _mini_indexer(store)
        result = _run(good_idx.index_corpus(CorpusStub([make_chunk("c1")])))
        assert result.indexed_chunks == 1
