"""
backend/src/rag/factory.py
DataLens Stage 6 Wave 4 — Retrieval strategy factory

Assembles the three approved retrieval configurations and nothing else:

    ┌───────────────────────┬──────────────┬───────────────┬───────┬────────┐
    │ strategy              │ embedding   │ vector store  │ BM25  │ fusion │
    ├───────────────────────┼──────────────┼───────────────┼───────┼────────┤
    │ faiss_minilm          │ MiniLM      │ FaissVector…  │ yes   │ RRF    │
    │ pgvector_bge          │ BGE         │ PgVectorStore │ no    │ —      │
    │ hybrid_pgvector_bge   │ BGE         │ PgVectorStore │ yes   │ RRF    │
    └───────────────────────┴──────────────┴───────────────┴───────┴────────┘

Construction is lazy and side-effect free: default providers are instantiated
without a model or factory, so no embedding model loads and nothing is
downloaded at factory time. pgvector-backed strategies require explicit admin
and reader engines (or a fully injected store) — the Stage 5 engine
separation is never bypassed or guessed at.

All incompatible configurations fail fast with typed errors:
    UnknownStrategyError          — identifier outside the three strategies
    StrategyConfigurationError    — missing engines, wrong store/provider for
                                    the strategy, or BM25 attached to the
                                    vector-only strategy
    EmbeddingSpaceMismatchError   — provider/store embedding-space conflict
"""

from __future__ import annotations

from typing import Optional

from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.embeddings import (
    BGEProvider,
    EmbeddingProvider,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
    ensure_space_compatibility,
)
from backend.src.rag.retriever import (
    RetrieverService,
    StrategyConfigurationError,
)
from backend.src.rag.schemas import EmbeddingSpace, RetrievalStrategy
from backend.src.rag.stores.faiss_store import FaissVectorStore
from backend.src.rag.stores.pgvector_store import PgVectorStore


class UnknownStrategyError(ValueError):
    """Raised for strategy identifiers outside the three approved configs."""


#: strategy → embedding space the whole configuration must operate in.
STRATEGY_SPACES: dict = {
    RetrievalStrategy.FAISS_MINILM: EmbeddingSpace.MINILM_384,
    RetrievalStrategy.PGVECTOR_BGE: EmbeddingSpace.BGE_SMALL_384,
    RetrievalStrategy.HYBRID_PGVECTOR_BGE: EmbeddingSpace.BGE_SMALL_384,
}

#: strategy → default embedding provider class (lazy, model-free).
STRATEGY_PROVIDERS: dict = {
    RetrievalStrategy.FAISS_MINILM: MiniLMProvider,
    RetrievalStrategy.PGVECTOR_BGE: BGEProvider,
    RetrievalStrategy.HYBRID_PGVECTOR_BGE: BGEProvider,
}


def _coerce_strategy(strategy) -> RetrievalStrategy:
    if isinstance(strategy, RetrievalStrategy):
        return strategy
    try:
        return RetrievalStrategy(strategy)
    except ValueError:
        allowed = ", ".join(s.value for s in RetrievalStrategy)
        raise UnknownStrategyError(
            f"Unknown retrieval strategy '{strategy}'. Allowed strategies: {allowed}."
        ) from None


def build_retriever(
    strategy,
    *,
    provider: Optional[EmbeddingProvider] = None,
    vector_store=None,
    bm25: Optional[BM25Retriever] = None,
    admin_engine=None,
    reader_engine=None,
    rrf_k: int = 60,
) -> RetrieverService:
    """
    Construct the RetrieverService for `strategy` with injected overrides.

    Args:
        strategy: One of 'faiss_minilm' | 'pgvector_bge' |
            'hybrid_pgvector_bge' (enum or string).
        provider: Optional provider override; defaults are strategy-correct
            and constructed lazily (no model loading here).
        vector_store: Optional store override; defaults are FaissVectorStore
            for faiss_minilm and PgVectorStore for the pgvector strategies.
        bm25: Optional BM25Retriever override. Required (or defaulted) for
            the hybrid strategies; forbidden for pgvector_bge.
        admin_engine / reader_engine: Stage 5 async engines; mandatory for
            pgvector strategies unless a store is injected.
        rrf_k: RRF smoothing constant forwarded to the service.
    """
    strat = _coerce_strategy(strategy)
    expected_space = STRATEGY_SPACES[strat]

    # Provider: default per strategy, validated against the expected space.
    if provider is None:
        provider = STRATEGY_PROVIDERS[strat]()
    elif provider.embedding_space is not expected_space:
        raise StrategyConfigurationError(
            f"Strategy '{strat.value}' operates in embedding space "
            f"'{expected_space.value}' but the injected provider "
            f"'{provider.model_id}' declares '{provider.embedding_space.value}'."
        )

    # Vector store: default per strategy (pgvector needs engines).
    if vector_store is None:
        if strat is RetrievalStrategy.FAISS_MINILM:
            vector_store = FaissVectorStore()
        else:
            if admin_engine is None or reader_engine is None:
                raise StrategyConfigurationError(
                    f"Strategy '{strat.value}' requires the pgvector store; pass "
                    "admin_engine and reader_engine (or an injected vector_store)."
                )
            vector_store = PgVectorStore(
                admin_engine=admin_engine, reader_engine=reader_engine
            )
    elif vector_store.embedding_space is not expected_space:
        raise StrategyConfigurationError(
            f"Strategy '{strat.value}' requires an embedding space "
            f"'{expected_space.value}' store, but the injected store serves "
            f"'{vector_store.embedding_space.value}'."
        )

    # Cross-check provider vs store spaces (raises typed mismatch error).
    try:
        ensure_space_compatibility(provider.embedding_space, vector_store.embedding_space)
    except EmbeddingSpaceMismatchError:
        raise

    # BM25: attached exactly for the two hybrid strategies.
    if strat is RetrievalStrategy.PGVECTOR_BGE:
        if bm25 is not None:
            raise StrategyConfigurationError(
                "Strategy 'pgvector_bge' is vector-only; a BM25 retriever must "
                "not be attached."
            )
    elif bm25 is None:
        bm25 = BM25Retriever([])  # empty corpus; indexer fills it via replace_corpus

    return RetrieverService(
        strategy=strat,
        provider=provider,
        vector_store=vector_store,
        bm25=bm25,
        rrf_k=rrf_k,
    )
