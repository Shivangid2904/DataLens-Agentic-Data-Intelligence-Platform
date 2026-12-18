"""
backend/src/rag/stores/base.py
DataLens Stage 6 — Common VectorStore abstraction

Contract shared by every vector store backend (FAISS adapter, PostgreSQL
pgvector store, and any future backend).

Design rules:
  - Independent of FastAPI, LangGraph and any HTTP layer.
  - Input units are `DocumentChunk`; output units are `RetrievedChunk`, so a
    store result can flow directly into RRF fusion or the future unified
    retriever without conversion.
  - Every store declares exactly one `embedding_space` it serves.  The store
    validates the `EmbeddingProvider` handed to it against that space on BOTH
    the write path (upsert) and the read path (search), and never accepts or
    emits vectors whose dimension disagrees with the provider's declared
    dimension.  Equal dimensionality never implies compatibility: a MiniLM
    384-d vector must never enter a BGE-tagged store and vice versa.
  - Writes go through the store's write connection (admin engine for
    PostgreSQL); reads go through its read connection (reader engine).
  - Metadata filters are the same trio used by the BM25 adapter (doc_type,
    table_name, source) plus optional JSONB containment for arbitrary
    metadata predicates.
  - Async interface throughout: the FAISS backend performs its (cheap,
    CPU-local) work inside async methods so callers need not care which
    backend they hold.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence

from backend.src.rag.embeddings import (
    EmbeddingDimensionError,
    EmbeddingProvider,
    ensure_space_compatibility,
    l2_normalize,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    EmbeddingSpace,
    RetrievedChunk,
)


class VectorStoreError(RuntimeError):
    """Sanitised store failure — never carries raw driver errors or data."""


class VectorStore(ABC):
    """
    Abstract asynchronous vector store over DocumentChunk metadata.

    Concrete stores set `embedding_space` (the single space they serve) and
    implement the four operations below.
    """

    #: The one embedding space this store persists and searches.
    embedding_space: EmbeddingSpace

    # ── Validation helpers shared by all backends ─────────────────────────

    def _validate_provider(self, provider: EmbeddingProvider) -> None:
        """Refuse providers from any space other than this store's space."""
        ensure_space_compatibility(provider.embedding_space, self.embedding_space)

    def _validate_vector(self, vector: Sequence[float], provider: EmbeddingProvider) -> List[float]:
        """Dimension check + L2 normalisation of one vector."""
        if len(vector) != provider.dimension:
            raise EmbeddingDimensionError(
                f"Vector of length {len(vector)} rejected: provider "
                f"'{provider.model_id}' (space {provider.embedding_space.value}) "
                f"declares dimension {provider.dimension}."
            )
        return l2_normalize([float(x) for x in vector])

    def _resolve_query_vector(
        self,
        query: "str | Sequence[float]",
        provider: EmbeddingProvider,
    ) -> List[float]:
        """
        Accept either a raw query vector or a query string.

        Strings are embedded through the (space-validated) provider; vectors
        are dimension-checked and L2-normalised locally.
        """
        self._validate_provider(provider)
        if isinstance(query, str):
            if not query.strip():
                raise VectorStoreError("Empty query string rejected by vector store")
            return provider.embed_query(query)
        return self._validate_vector(query, provider)

    # ── Interface ────────────────────────────────────────────────────────

    @abstractmethod
    async def upsert(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        provider: EmbeddingProvider,
    ) -> int:
        """
        Insert or replace chunks (matched by chunk_id) with their embeddings.

        Returns the number of chunk rows written.
        """

    @abstractmethod
    async def search(
        self,
        query: "str | Sequence[float]",
        top_k: int = 5,
        provider: Optional[EmbeddingProvider] = None,
        doc_type=None,
        table_name: Optional[str] = None,
        source: Optional[str] = None,
        metadata_filter: Optional[Dict] = None,
    ) -> List[RetrievedChunk]:
        """
        Nearest-neighbour search within this store's embedding space.

        `provider` is required when `query` is a string (for embedding) and is
        validated for space compatibility whenever supplied.
        """

    @abstractmethod
    async def delete_by_space(self, space: EmbeddingSpace) -> int:
        """Remove every vector stored under `space`; returns rows removed."""

    @abstractmethod
    async def count(self, space: Optional[EmbeddingSpace] = None) -> int:
        """Number of stored vectors, optionally scoped to a space."""
