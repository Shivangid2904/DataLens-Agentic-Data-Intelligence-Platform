"""
backend/src/rag/retriever.py
DataLens Stage 6 Wave 4 — Unified RetrieverService

Coordinates the Wave 1–3 building blocks into one strategy-driven retrieval
interface consumable by later Text-to-SQL agents and LangGraph nodes without
any FastAPI/LangGraph dependency:

    EmbeddingProvider ─┐
    VectorStore ───────┼─► RetrieverService.search(query, ...) → [RetrievedChunk]
    BM25Retriever ──────┤        │
    rrf fusion ─────────┴────────┘

Strategy semantics (fixed; the factory is the only place that assembles them):

    faiss_minilm        MiniLM + FAISS dense + BM25 lexical → RRF fusion
    pgvector_bge        BGE + pgvector dense only (BM25 is NEVER attached)
    hybrid_pgvector_bge BGE + pgvector dense + BM25 lexical → RRF fusion

Embedding-space isolation is enforced at construction: provider space must
equal the store's space (`minilm_384` ≠ `bge_small_384`, equal 384-d
notwithstanding), and the service further refuses a BM25 adapter for the
vector-only strategy or a missing one for the two hybrid strategies.

Determinism: dense and lexical candidate lists are produced by the stores and
BM25 adapter with score-descending/chunk_id-ascending tie-breaks, and RRF
breaks fused ties by discovery order then chunk_id — identical inputs always
yield identical outputs.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.embeddings import (
    EmbeddingProvider,
    ensure_space_compatibility,
)
from backend.src.rag.rrf import DEFAULT_RRF_K, reciprocal_rank_fusion
from backend.src.rag.schemas import (
    RetrievalStrategy,
    RetrievedChunk,
)
from backend.src.rag.stores.base import VectorStore, VectorStoreError


class RetrievalError(RuntimeError):
    """Typed retrieval-layer failure (wraps sanitised store errors)."""


class StrategyConfigurationError(ValueError):
    """Raised when components do not match the declared retrieval strategy."""


#: Strategies whose result list must fuse dense and lexical candidates via RRF.
HYBRID_STRATEGIES = frozenset(
    {RetrievalStrategy.FAISS_MINILM, RetrievalStrategy.HYBRID_PGVECTOR_BGE}
)


class RetrieverService:
    """
    Strategy-coordinated retrieval facade over provider + store + BM25 + RRF.
    """

    def __init__(
        self,
        *,
        strategy: RetrievalStrategy,
        provider: EmbeddingProvider,
        vector_store: VectorStore,
        bm25: Optional[BM25Retriever] = None,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        # Embedding-space isolation: provider must match the store it feeds.
        ensure_space_compatibility(provider.embedding_space, vector_store.embedding_space)

        if strategy in HYBRID_STRATEGIES and bm25 is None:
            raise StrategyConfigurationError(
                f"Strategy '{strategy.value}' requires a BM25Retriever for RRF "
                f"fusion; construct it via backend.src.rag.factory.build_retriever."
            )
        if strategy is RetrievalStrategy.PGVECTOR_BGE and bm25 is not None:
            raise StrategyConfigurationError(
                "Strategy 'pgvector_bge' is vector-only; attaching a BM25 "
                "retriever is not permitted."
            )

        self.strategy = strategy
        self.provider = provider
        self.vector_store = vector_store
        self.bm25 = bm25
        self.rrf_k = rrf_k

    # ── Public retrieval interface ───────────────────────────────────────

    async def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type=None,
        table_name: Optional[str] = None,
        source: Optional[str] = None,
        metadata_filter: Optional[Dict] = None,
    ) -> List[RetrievedChunk]:
        """
        Execute the configured strategy for `query`.

        The same doc_type / table_name / source filters are forwarded to BOTH
        retrieval paths wherever supported: every store implements the full
        trio plus JSONB metadata containment, while the BM25 adapter supports
        the trio natively — metadata_filter is applied to lexical hits as an
        exact key/value post-filter before fusion so both paths always agree
        on the candidate set.

        Returns [] for blank queries, empty stores/corpora, or filter sets
        that match nothing — never an exception for those cases.
        """
        if not isinstance(query, str) or not query.strip():
            return []

        shared = {
            "doc_type": doc_type,
            "table_name": table_name,
            "source": source,
        }

        # Dense path (every strategy).
        try:
            dense = await self.vector_store.search(
                query,
                top_k=top_k,
                provider=self.provider,
                metadata_filter=metadata_filter,
                **shared,
            )
        except VectorStoreError as exc:
            raise RetrievalError(str(exc)) from exc

        # Vector-only strategy: normalise provenance and clamp to top_k.
        if self.bm25 is None:
            effective_k = max(1, top_k)
            return [
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=hit.score,
                    rank=position,
                    strategy=self.strategy,
                    retriever=hit.retriever,
                )
                for position, hit in enumerate(dense[:effective_k], start=1)
            ]

        # Lexical path (hybrid strategies only).
        lexical = self.bm25.search(query, top_k=top_k, **shared)
        if metadata_filter:
            lexical = [
                hit for hit in lexical
                if self._metadata_matches(hit.chunk, metadata_filter)
            ]

        fused = reciprocal_rank_fusion(
            [dense, lexical],
            top_k=top_k,
            rrf_k=self.rrf_k,
            strategy=self.strategy,
        )
        return fused

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _metadata_matches(chunk, metadata_filter: Dict) -> bool:
        """Exact key/value containment over chunk.metadata (JSONB semantics)."""
        return all(chunk.metadata.get(k) == v for k, v in metadata_filter.items())
