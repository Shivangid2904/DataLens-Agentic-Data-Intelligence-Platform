"""
backend/tests/test_rag_factory.py
Stage 6 Wave 4 — offline unit tests for the strategy factory.
"""
from __future__ import annotations

import sys

import pytest

from backend.tests._rag_w4_helpers import (
    FakeBM25,
    StubVectorStore,
    bge_provider,
    mini_provider,
)

from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.embeddings import (
    BGEProvider,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
)
from backend.src.rag.factory import (
    STRATEGY_SPACES,
    UnknownStrategyError,
    build_retriever,
)
from backend.src.rag.retriever import StrategyConfigurationError
from backend.src.rag.schemas import EmbeddingSpace, RetrievalStrategy
from backend.src.rag.stores.faiss_store import FaissVectorStore
from backend.src.rag.stores.pgvector_store import PgVectorStore


class TestStrategyConstruction:
    def test_faiss_minilm_configuration(self):
        service = build_retriever("faiss_minilm")
        assert service.strategy is RetrievalStrategy.FAISS_MINILM
        assert isinstance(service.provider, MiniLMProvider)
        assert isinstance(service.vector_store, FaissVectorStore)
        assert isinstance(service.bm25, BM25Retriever)
        assert service.provider.embedding_space is EmbeddingSpace.MINILM_384

    def test_pgvector_bge_configuration(self):
        admin, reader = object(), object()
        service = build_retriever(
            RetrievalStrategy.PGVECTOR_BGE,
            admin_engine=admin, reader_engine=reader,
        )
        assert service.strategy is RetrievalStrategy.PGVECTOR_BGE
        assert isinstance(service.provider, BGEProvider)
        assert isinstance(service.vector_store, PgVectorStore)
        assert service.vector_store._admin_engine is admin
        assert service.vector_store._reader_engine is reader
        assert service.bm25 is None  # vector-only: BM25 never configured

    def test_hybrid_pgvector_bge_configuration(self):
        service = build_retriever(
            "hybrid_pgvector_bge", admin_engine=object(), reader_engine=object()
        )
        assert service.strategy is RetrievalStrategy.HYBRID_PGVECTOR_BGE
        assert isinstance(service.provider, BGEProvider)
        assert isinstance(service.vector_store, PgVectorStore)
        assert isinstance(service.bm25, BM25Retriever)

    def test_enum_and_string_identifiers_equivalent(self):
        by_str = build_retriever("faiss_minilm")
        by_enum = build_retriever(RetrievalStrategy.FAISS_MINILM)
        assert type(by_str) is type(by_enum)
        assert by_str.strategy is by_enum.strategy

    def test_rrf_k_forwarded(self):
        service = build_retriever("faiss_minilm", rrf_k=42)
        assert service.rrf_k == 42


class TestStrategyValidation:
    def test_unknown_strategy_string_rejected(self):
        with pytest.raises(UnknownStrategyError) as exc:
            build_retriever("dense_everything")
        assert "faiss_minilm" in str(exc.value)
        assert "hybrid_pgvector_bge" in str(exc.value)

    def test_unknown_strategy_none_rejected(self):
        with pytest.raises(UnknownStrategyError):
            build_retriever(None)

    def test_pgvector_strategy_requires_engines(self):
        for label in ("pgvector_bge", "hybrid_pgvector_bge"):
            with pytest.raises(StrategyConfigurationError) as exc:
                build_retriever(label)
            assert "admin_engine" in str(exc.value)

    def test_injected_provider_wrong_space_rejected(self):
        with pytest.raises(StrategyConfigurationError):
            build_retriever("faiss_minilm", provider=bge_provider())

    def test_injected_store_wrong_space_rejected(self):
        bge_store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        with pytest.raises(StrategyConfigurationError):
            build_retriever("faiss_minilm", vector_store=bge_store)

        mini_store = StubVectorStore(EmbeddingSpace.MINILM_384)
        with pytest.raises(StrategyConfigurationError):
            build_retriever(
                "hybrid_pgvector_bge", vector_store=mini_store,
                admin_engine=object(), reader_engine=object(),
            )

    def test_provider_store_space_conflict_short_circuits_as_config_error(self):
        # Any provider/store disagreement necessarily violates the strategy's
        # pinned space first, so the factory surfaces StrategyConfigurationError;
        # the raw EmbeddingSpaceMismatchError contract is asserted in
        # test_rag_retriever.TestConstructorValidation.
        bge_store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        with pytest.raises(StrategyConfigurationError):
            build_retriever("faiss_minilm", vector_store=bge_store)

    def test_bm25_attached_to_vector_only_rejected(self):
        with pytest.raises(StrategyConfigurationError):
            build_retriever(
                "pgvector_bge", bm25=FakeBM25(),
                admin_engine=object(), reader_engine=object(),
            )

    def test_strategy_space_map_covers_all_strategies(self):
        assert set(STRATEGY_SPACES) == set(RetrievalStrategy)


class TestDependencyInjection:
    def test_injected_components_are_reused(self):
        provider = mini_provider()
        store = StubVectorStore(EmbeddingSpace.MINILM_384)
        bm25 = FakeBM25()
        service = build_retriever(
            "faiss_minilm", provider=provider, vector_store=store, bm25=bm25
        )
        assert service.provider is provider
        assert service.vector_store is store
        assert service.bm25 is bm25

    def test_injected_stub_store_accepted_for_matching_strategy(self):
        store = StubVectorStore(EmbeddingSpace.BGE_SMALL_384)
        service = build_retriever(
            "pgvector_bge", vector_store=store, provider=bge_provider()
        )
        assert service.vector_store is store

    def test_factory_construction_does_not_load_models(self):
        import backend.src.rag.factory as factory_module

        assert "sentence_transformers" not in sys.modules
        service = build_retriever("faiss_minilm")
        assert service.provider.model_loaded is False
        hybrid = build_retriever(
            "hybrid_pgvector_bge", admin_engine=object(), reader_engine=object()
        )
        assert hybrid.provider.model_loaded is False
        assert "sentence_transformers" not in sys.modules
        assert factory_module  # imported cleanly alongside stores (faiss only)
