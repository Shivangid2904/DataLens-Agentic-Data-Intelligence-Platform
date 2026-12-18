"""
backend/tests/test_rag_indexer.py
Stage 6 Wave 4 — offline unit tests for the corpus indexing pipeline.

Uses stub stores and fake embedding models; the real Wave 1 corpus on disk
is exercised once end-to-end (offline JSON load only).
"""
from __future__ import annotations

import pytest

from backend.tests._rag_w4_helpers import (
    CorpusStub,
    FakeModel,
    FailingModel,
    StubVectorStore,
    bge_provider,
    make_chunk,
    mini_provider,
)

from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.corpus import Corpus, default_corpus_dir
from backend.src.rag.embeddings import (
    EmbeddingDimensionError,
    EmbeddingSpaceMismatchError,
)
from backend.src.rag.indexer import CorpusIndexer, IndexingError, IndexingResult
from backend.src.rag.schemas import EmbeddingSpace, RetrievalStrategy
from backend.src.rag.stores.base import VectorStoreError


def _mini_indexer(store, provider=None, bm25=None, batch_size=16):
    if bm25 is None:
        bm25 = BM25Retriever([])
    return CorpusIndexer(
        strategy=RetrievalStrategy.FAISS_MINILM,
        provider=provider or mini_provider(),
        vector_store=store,
        bm25=bm25,
        batch_size=batch_size,
    )


def _bge_indexer(store, provider=None, bm25=None, batch_size=16):
    return CorpusIndexer(
        strategy=RetrievalStrategy.HYBRID_PGVECTOR_BGE,
        provider=provider or bge_provider(),
        vector_store=store,
        bm25=bm25,
        batch_size=batch_size,
    )


def _run(coro):
    import asyncio

    return asyncio.run(coro)


class TestConstructorValidation:
    def test_space_mismatch_rejected(self):
        bge_store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        with pytest.raises(EmbeddingSpaceMismatchError):
            _mini_indexer(bge_store)

    def test_hybrid_requires_bm25(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        with pytest.raises(IndexingError):
            CorpusIndexer(
                strategy=RetrievalStrategy.FAISS_MINILM,
                provider=mini_provider(), vector_store=store, bm25=None,
            )

    def test_vector_only_forbids_bm25(self):
        store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        with pytest.raises(IndexingError):
            CorpusIndexer(
                strategy=RetrievalStrategy.PGVECTOR_BGE,
                provider=bge_provider(), vector_store=store,
                bm25=BM25Retriever([]),
            )

    def test_invalid_batch_size_rejected(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        with pytest.raises(IndexingError):
            _mini_indexer(store, batch_size=0)

    def test_minilm_provider_never_indexes_pgvector_store(self):
        # Real pgvector store (engines unused offline) refuses MiniLM input.
        from backend.src.rag.stores.pgvector_store import PgVectorStore

        store = PgVectorStore(admin_engine=object(), reader_engine=object())
        with pytest.raises(EmbeddingSpaceMismatchError):
            _mini_indexer(store)


class TestIndexCorpus:
    def test_real_corpus_end_to_end_statistics(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        model = FakeModel()
        provider = mini_provider(model)
        bm25 = BM25Retriever([])
        indexer = _mini_indexer(store, provider, bm25, batch_size=10)

        result = _run(indexer.index_corpus())

        corpus = Corpus.load(default_corpus_dir())
        assert isinstance(result, IndexingResult)
        assert result.total_chunks == len(corpus.chunks) == 43
        assert result.indexed_chunks == 43
        assert result.batch_count == 5          # ceil(43 / 10)
        assert result.batch_size == 10
        assert result.embedding_space == "minilm_384"
        assert result.strategy is RetrievalStrategy.FAISS_MINILM
        assert result.store_count == 43
        assert result.lexical_indexed is True

        # Batched embedding: 5 encode() calls with deterministic sizes.
        assert [len(c) for c in model.calls] == [10, 10, 10, 10, 3]
        # Vector upserts carry provider-space-tagged batches.
        assert len(store.upsert_batches) == 5
        assert all(
            b["provider_space"] == "minilm_384" and b["provider_dimension"] == 384
            for b in store.upsert_batches
        )
        # Lexical corpus mirrors the vector corpus exactly.
        assert bm25.corpus_size == 43
        assert bm25.chunk_ids() == [c.chunk_id for c in corpus.chunks]

    def test_reindex_does_not_duplicate(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        indexer = _mini_indexer(store, bm25=bm25, batch_size=8)

        first = _run(indexer.index_corpus())
        second = _run(indexer.index_corpus())

        assert second.total_chunks == first.total_chunks
        assert second.store_count == first.store_count == 43
        assert second.indexed_chunks == 43
        assert bm25.corpus_size == 43  # rebuilt, not appended
        assert len(store.stored_ids) == len(set(store.stored_ids))

    def test_second_run_preserves_unique_stored_ids(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        indexer = _mini_indexer(store)
        _run(indexer.index_corpus())
        _run(indexer.index_corpus())
        ids = store.stored_ids
        assert len(ids) == len(set(ids)) == 43


class TestIndexStubCorpus:
    def test_batch_embedding_and_upsert(self):
        store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        model = FakeModel()
        provider = bge_provider(model)
        bm25 = BM25Retriever([])
        indexer = _bge_indexer(store, provider, bm25, batch_size=2)

        chunks = [make_chunk(f"sql_example_ex{i:02d}", f"q{i}") for i in range(1, 6)]
        result = _run(indexer.index_corpus(CorpusStub(chunks)))

        assert result.total_chunks == 5
        assert result.indexed_chunks == 5
        assert result.batch_count == 3
        assert [len(c) for c in model.calls] == [2, 2, 1]
        assert len(store.upsert_batches) == 3
        assert store.upsert_batches[0]["chunk_ids"] == [
            "sql_example_ex01", "sql_example_ex02"
        ]
        assert store.upsert_batches[2]["chunk_ids"] == ["sql_example_ex05"]
        assert all(
            b["provider_space"] == "bge_small_384" for b in store.upsert_batches
        )
        assert result.embedding_space == "bge_small_384"
        assert result.strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE
        assert result.lexical_indexed is True
        assert bm25.chunk_ids() == [c.chunk_id for c in chunks]

    def test_vector_only_indexer_skips_lexical(self):
        store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        indexer = CorpusIndexer(
            strategy=RetrievalStrategy.PGVECTOR_BGE,
            provider=bge_provider(), vector_store=store, bm25=None,
        )
        result = _run(indexer.index_corpus(CorpusStub([make_chunk("c1"), make_chunk("c2")])))
        assert result.lexical_indexed is False
        assert result.indexed_chunks == 2
        assert result.batch_count == 1

    def test_empty_corpus_statistics(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = BM25Retriever([])
        indexer = _mini_indexer(store, bm25=bm25)
        result = _run(indexer.index_corpus(CorpusStub([])))
        assert result.total_chunks == 0
        assert result.indexed_chunks == 0
        assert result.batch_count == 0
        assert result.store_count == 0
        assert result.lexical_indexed is True
        assert bm25.corpus_size == 0
        assert store.upsert_batches == []

    def test_duplicate_chunk_ids_rejected(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        indexer = _mini_indexer(store)
        dup_a = make_chunk("dup_id", "one")
        dup_b = make_chunk("dup_id", "two")
        with pytest.raises(IndexingError) as exc:
            _run(indexer.index_corpus(CorpusStub([dup_a, dup_b])))
        assert "duplicate chunk ids" in str(exc.value)
        assert store.upsert_batches == []

    def test_embedding_failure_aborts_with_typed_error(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        provider = mini_provider(FailingModel())
        indexer = _mini_indexer(store, provider)
        with pytest.raises(IndexingError) as exc:
            _run(indexer.index_corpus(CorpusStub([make_chunk("c1")])))
        assert "batch 1" in str(exc.value)

    def test_store_failure_aborts_with_typed_error(self):
        store = StubVectorStore(EmbeddingSpace.MINILM_384, raise_on_upsert=True)
        indexer = _mini_indexer(store)
        with pytest.raises(IndexingError) as exc:
            _run(indexer.index_corpus(CorpusStub([make_chunk("c1")])))
        assert "batch 1" in str(exc.value)

    def test_count_failure_surfaces_typed_error(self):
        class _CountBoom(StubVectorStore):
            async def count(self, space=None):
                raise VectorStoreError("count boom")

        store = _CountBoom(EmbeddingSpace.MINILM_384)
        indexer = _mini_indexer(store)
        with pytest.raises(IndexingError):
            _run(indexer.index_corpus(CorpusStub([make_chunk("c1")])))

    def test_embedding_dimension_failure_is_typed(self):
        # Provider emits wrong-dimension vectors through the stub model.
        class _ShortModel(FakeModel):
            def encode(self, texts, normalize_embeddings=False, **kwargs):
                self.calls.append(list(texts))
                return [[1.0, 0.0] for _ in texts]

        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        provider = mini_provider(_ShortModel())
        indexer = _mini_indexer(store, provider)
        with pytest.raises(IndexingError):
            _run(indexer.index_corpus(CorpusStub([make_chunk("c1")])))
