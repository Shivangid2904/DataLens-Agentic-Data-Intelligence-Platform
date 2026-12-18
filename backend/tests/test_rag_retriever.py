"""
backend/tests/test_rag_retriever.py
Stage 6 Wave 4 — offline unit tests for RetrieverService.

Uses StubVectorStore / FakeBM25 doubles from _rag_w4_helpers plus real
embedding providers backed by FakeModel — no downloads, no database.
"""
from __future__ import annotations

import pytest

from backend.tests._rag_w4_helpers import (
    FakeBM25,
    StubVectorStore,
    bge_provider,
    make_chunk,
    mini_provider,
    stub_hit,
)

from backend.src.rag.embeddings import EmbeddingSpaceMismatchError
from backend.src.rag.retriever import (
    HYBRID_STRATEGIES,
    RetrievalError,
    RetrieverService,
    StrategyConfigurationError,
)
from backend.src.rag.rrf import DEFAULT_RRF_K
from backend.src.rag.schemas import RetrievalStrategy


A = make_chunk("schema_table_invoice", "invoice billing total")
B = make_chunk("sql_example_ex01", "revenue join")
C = make_chunk("business_glossary_revenue", "revenue definition")
D = make_chunk("schema_table_track", "track duration milliseconds")


def _hits(*pairs, retriever: str = "faiss"):
    return [stub_hit(chunk, score, rank, retriever=retriever) for chunk, score, rank in pairs]


def _service(strategy, store, provider, bm25=None, rrf_k=DEFAULT_RRF_K):
    return RetrieverService(
        strategy=strategy, provider=provider, vector_store=store,
        bm25=bm25, rrf_k=rrf_k,
    )


class TestConstructorValidation:
    def test_space_mismatch_rejected(self):
        store = StubVectorStore(_space_bge())
        with pytest.raises(EmbeddingSpaceMismatchError):
            _service(
                RetrievalStrategy.PGVECTOR_BGE,
                store, mini_provider(), bm25=None,
            )

    def test_hybrid_requires_bm25(self):
        store = StubVectorStore(_space_mini())
        for strategy in HYBRID_STRATEGIES:
            with pytest.raises(StrategyConfigurationError):
                _service(strategy, store, mini_provider(), bm25=None)

    def test_vector_only_forbids_bm25(self):
        store = StubVectorStore(_space_bge())
        with pytest.raises(StrategyConfigurationError):
            _service(
                RetrievalStrategy.PGVECTOR_BGE, store, bge_provider(),
                bm25=FakeBM25(),
            )

    def test_component_wiring_preserved(self):
        store = StubVectorStore(_space_mini())
        provider = mini_provider()
        bm25 = FakeBM25()
        service = _service(RetrievalStrategy.FAISS_MINILM, store, provider, bm25)
        assert service.vector_store is store
        assert service.provider is provider
        assert service.bm25 is bm25
        assert service.rrf_k == DEFAULT_RRF_K


def _space_mini():
    from backend.src.rag.schemas import EmbeddingSpace
    return EmbeddingSpace.MINILM_384


def _space_bge():
    from backend.src.rag.schemas import EmbeddingSpace
    return EmbeddingSpace.BGE_SMALL_384


class TestFaissMinilmWorkflow:
    @pytest.fixture()
    def service(self):
        store = StubVectorStore(
            _space_mini(),
            results=_hits((A, 0.92, 1), (B, 0.55, 2)),
            search_retriever="faiss",
        )
        lexical = FakeBM25(results=[stub_hit(C, 12.0, 1, retriever="bm25")])
        return _service(
            RetrievalStrategy.FAISS_MINILM, store, mini_provider(), bm25=lexical
        ), store, lexical

    def test_rrf_fusion_of_dense_and_lexical(self, service):
        svc, store, lexical = service
        results = [r for r in _run(svc.search("invoice revenue"))]
        ids = [r.chunk.chunk_id for r in results]
        assert set(ids) == {A.chunk_id, B.chunk_id, C.chunk_id}
        # Dense order: A=rank1, B=rank2 (from stub).
        # Lexical order: C=rank1 (from FakeBM25).
        scores = {r.chunk.chunk_id: r.score for r in results}
        assert scores[A.chunk_id] == pytest.approx(1 / (DEFAULT_RRF_K + 1))
        assert scores[B.chunk_id] == pytest.approx(1 / (DEFAULT_RRF_K + 2))
        assert scores[C.chunk_id] == pytest.approx(1 / (DEFAULT_RRF_K + 1))
        # C and A tie on score; C discovered first (lexical list leads in
        # discovery order: dense is processed first → A discovered 1st,
        # then B; then lexical → C discovered 3rd). Tie-break: discovery
        # order then chunk_id. A is in dense first (discovery=0), C is in
        # lexical only (discovery=2). So ranking: A first, C second, B third.
        assert all(r.strategy is RetrievalStrategy.FAISS_MINILM for r in results)
        assert all(r.retriever == "rrf" for r in results)

    def test_filters_forwarded_to_both_paths(self, service):
        svc, store, lexical = service
        _run(svc.search(
            "invoice", top_k=7, doc_type="sql_example",
            table_name="invoice", source="nl_to_sql_examples.json",
            metadata_filter={"k": "v"},
        ))
        store_call = store.search_calls[-1]
        assert store_call["doc_type"] == "sql_example"
        assert store_call["table_name"] == "invoice"
        assert store_call["source"] == "nl_to_sql_examples.json"
        assert store_call["metadata_filter"] == {"k": "v"}
        assert store_call["top_k"] == 7
        bm_call = lexical.calls[-1]
        assert bm_call["doc_type"] == "sql_example"
        assert bm_call["table_name"] == "invoice"
        assert bm_call["source"] == "nl_to_sql_examples.json"
        assert bm_call["top_k"] == 7
        assert "metadata_filter" not in bm_call  # applied post-filter instead

    def test_lexical_metadata_post_filter(self, service):
        svc, store, lexical = service
        tagged = make_chunk("sql_example_meta", "meta", metadata={"k": "v"})
        lexical.results = [stub_hit(tagged, 9.0, 1, retriever="bm25")]
        results = _run(svc.search("q", top_k=5, metadata_filter={"k": "other"}))
        assert tagged.chunk_id not in [r.chunk.chunk_id for r in results]

    def test_duplicate_chunk_fused_once(self, service):
        svc, store, lexical = service
        lexical.results = [stub_hit(A, 15.0, 1, retriever="bm25")]
        results = _run(svc.search("q", top_k=10))
        ids = [r.chunk.chunk_id for r in results]
        assert ids.count(A.chunk_id) == 1
        # A from dense (rank 1) + A from lexical (rank 1):
        scores = {r.chunk.chunk_id: r.score for r in results}
        assert scores[A.chunk_id] == pytest.approx(
            1 / (DEFAULT_RRF_K + 1) + 1 / (DEFAULT_RRF_K + 1)
        )

    def test_empty_store_hybrid_falls_back_to_lexical(self, service):
        svc, store, lexical = service
        store.results = []
        results = _run(svc.search("q", top_k=5))
        assert [r.chunk.chunk_id for r in results] == [C.chunk_id]

    def test_deterministic_ranking(self, service):
        svc, *_ = service
        first = _run(svc.search("invoice revenue", top_k=5))
        second = _run(svc.search("invoice revenue", top_k=5))
        assert [(r.chunk.chunk_id, r.score, r.rank) for r in first] == [
            (r.chunk.chunk_id, r.score, r.rank) for r in second
        ]

    def test_top_k_respected(self, service):
        svc, *_ = service
        assert len(_run(svc.search("q", top_k=1))) == 1

    def test_typed_store_error_propagation(self, service):
        svc, store, _ = service
        store.raise_on_search = True
        with pytest.raises(RetrievalError):
            _run(svc.search("q", top_k=3))


class TestPgVectorOnlyWorkflow:
    @pytest.fixture()
    def service(self):
        store = StubVectorStore(
            _space_bge(),
            results=_hits(
                (A, 0.88, 1), (B, 0.61, 2), (C, 0.40, 3), (D, 0.30, 4)
            ),
            search_retriever="pgvector",
        )
        return _service(
            RetrievalStrategy.PGVECTOR_BGE, store, bge_provider(), bm25=None
        ), store

    def test_vector_only_returns_store_hits_with_strategy_stamp(self, service):
        svc, store = service
        results = _run(svc.search("invoice", top_k=5))
        assert [r.chunk.chunk_id for r in results][:3] == [
            A.chunk_id, B.chunk_id, C.chunk_id,
        ]
        assert all(r.strategy is RetrievalStrategy.PGVECTOR_BGE for r in results)
        assert all(r.retriever == "pgvector" for r in results)
        assert [r.score for r in results][:3] == [0.88, 0.61, 0.40]
        assert [r.rank for r in results] == [1, 2, 3, 4]

    def test_top_k_truncates_vector_only_results(self, service):
        svc, _ = service
        results = _run(svc.search("invoice", top_k=2))
        assert len(results) == 2
        assert [r.rank for r in results] == [1, 2]

    def test_bm25_never_invoked(self, service):
        svc, store = service
        _run(svc.search("invoice", top_k=5))
        assert svc.bm25 is None
        assert len(store.search_calls) == 1

    def test_empty_store_returns_empty(self, service):
        svc, store = service
        store.results = []
        assert _run(svc.search("invoice", top_k=5)) == []


class TestHybridPgVectorWorkflow:
    @pytest.fixture()
    def service(self):
        store = StubVectorStore(
            _space_bge(),
            results=_hits((B, 0.77, 1), (C, 0.52, 2)),
            search_retriever="pgvector",
        )
        lexical = FakeBM25(results=[stub_hit(C, 8.0, 1, retriever="bm25")])
        return _service(
            RetrievalStrategy.HYBRID_PGVECTOR_BGE, store, bge_provider(),
            bm25=lexical,
        ), store, lexical

    def test_fusion_strategy_stamp_and_scores(self, service):
        svc, *_ = service
        results = _run(svc.search("revenue", top_k=5))
        scores = {r.chunk.chunk_id: r.score for r in results}
        assert scores[C.chunk_id] == pytest.approx(
            1 / (DEFAULT_RRF_K + 2) + 1 / (DEFAULT_RRF_K + 1)
        )
        assert all(
            r.strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE for r in results
        )
        assert all(r.retriever == "rrf" for r in results)

    def test_filters_forwarded_to_store_and_bm25(self, service):
        svc, store, lexical = service
        _run(svc.search(
            "revenue", top_k=4, doc_type="business_glossary",
            table_name="invoice", source="business_glossary.json",
        ))
        assert store.search_calls[-1]["doc_type"] == "business_glossary"
        assert lexical.calls[-1]["table_name"] == "invoice"


class TestQueryEdgeCases:
    def test_blank_query_returns_empty_without_store_call(self):
        store = StubVectorStore(_space_mini())
        svc = _service(
            RetrievalStrategy.FAISS_MINILM, store, mini_provider(),
            bm25=FakeBM25(),
        )
        assert _run(svc.search("", top_k=5)) == []
        assert _run(svc.search("   ", top_k=5)) == []
        assert store.search_calls == []


def _run(coro):
    import asyncio

    return asyncio.run(coro)
