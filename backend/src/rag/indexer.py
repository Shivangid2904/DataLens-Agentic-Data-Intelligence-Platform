"""
backend/src/rag/indexer.py
DataLens Stage 6 Wave 4 — Corpus indexing pipeline

Connects the validated Wave 1 corpus to a strategy-matched vector store and
(when the strategy is hybrid) the BM25 lexical index:

    corpus.py (validated, deterministic chunk IDs)
        │
        ├─ batched provider.embed_documents(document texts)
        ├─ vector_store.upsert(chunks, vectors, provider)
        └─ bm25.replace_corpus(chunks)        [hybrid strategies only]

Guarantees:
  - Corpus validation/dedup logic is reused from corpus.py — never duplicated.
    A defensively re-checked chunk-ID uniqueness guard additionally rejects
    duplicate IDs even when a pre-built corpus object is injected directly.
  - Deterministic re-indexing: FAISS replaces rows by stable chunk_id,
    pgvector upserts on the chunk_id primary key, and BM25 rebuilds via
    replace_corpus — so a second run never inflates store counts or the
    lexical corpus.
  - Embedding text is a pure function of chunk fields (content + tables +
    doc_type + source), mirroring the BM25 searchable blob so both retrieval
    paths index the same textual signal.
  - Empty corpora produce zero-batch statistics without touching the store.
  - Embedding or storage failures abort indexing with a typed IndexingError
    naming the failing batch; nothing is silently skipped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from backend.src.rag.bm25_retriever import BM25Retriever
from backend.src.rag.corpus import Corpus, CorpusValidationError
from backend.src.rag.embeddings import (
    EmbeddingDimensionError,
    EmbeddingInputError,
    EmbeddingProvider,
    ensure_space_compatibility,
)
from backend.src.rag.retriever import HYBRID_STRATEGIES
from backend.src.rag.schemas import DocumentChunk, RetrievalStrategy
from backend.src.rag.stores.base import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """Typed indexing pipeline failure (embedding or storage stage)."""


class IndexingResult(BaseModel):
    """Statistics reported by CorpusIndexer.index_corpus()."""

    total_chunks: int = 0
    indexed_chunks: int = 0
    batch_count: int = 0
    batch_size: int = 0
    embedding_space: str = ""
    strategy: RetrievalStrategy
    store_count: int = 0
    lexical_indexed: bool = False


def _document_text(chunk: DocumentChunk) -> str:
    """Deterministic embedding input: content plus metadata signal terms."""
    parts = [chunk.content]
    parts.extend(chunk.tables)
    parts.append(chunk.doc_type.value)
    parts.append(chunk.source)
    return " ".join(p for p in parts if p)


class CorpusIndexer:
    """
    Batched corpus → vector-store (+ optional BM25) indexing service.

    Args:
        strategy: The retrieval strategy whose store/lexical indexes to build.
        provider: Strategy-matched embedding provider (space-validated).
        vector_store: Target store (space-validated against the provider).
        bm25: Lexical adapter; required for hybrid strategies, must be None
            for pgvector_bge.
        batch_size: Embedding batch size (default 16).
    """

    def __init__(
        self,
        *,
        strategy: RetrievalStrategy,
        provider: EmbeddingProvider,
        vector_store: VectorStore,
        bm25: Optional[BM25Retriever] = None,
        batch_size: int = 16,
    ) -> None:
        ensure_space_compatibility(provider.embedding_space, vector_store.embedding_space)

        if strategy in HYBRID_STRATEGIES and bm25 is None:
            raise IndexingError(
                f"Strategy '{strategy.value}' requires a BM25Retriever to index "
                "the lexical side."
            )
        if strategy is RetrievalStrategy.PGVECTOR_BGE and bm25 is not None:
            raise IndexingError(
                "Strategy 'pgvector_bge' is vector-only; a BM25 retriever must "
                "not be attached to its indexer."
            )
        if batch_size < 1:
            raise IndexingError(f"batch_size must be >= 1, got {batch_size}")

        self.strategy = strategy
        self.provider = provider
        self.vector_store = vector_store
        self.bm25 = bm25
        self.batch_size = batch_size

    # ── Pipeline ─────────────────────────────────────────────────────────

    async def index_corpus(
        self,
        corpus=None,
        corpus_dir: Optional[Path] = None,
    ) -> IndexingResult:
        """
        Index `corpus` (defaults to the validated Wave 1 corpus on disk).

        Accepts either a `Corpus` or any object exposing a `.chunks` list of
        `DocumentChunk` — tests inject lightweight corpus stubs this way.
        """
        if corpus is None:
            try:
                corpus = Corpus.load(corpus_dir)
            except CorpusValidationError as exc:
                raise IndexingError(f"corpus validation failed: {exc}") from exc

        chunks: list = list(getattr(corpus, "chunks", []))

        # Defensive duplicate-ID guard (corpus.load already enforces this).
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise IndexingError(f"duplicate chunk ids in corpus: {duplicates}")

        total = len(chunks)
        indexed = 0
        batches = 0

        for start in range(0, total, self.batch_size):
            batch_chunks = chunks[start : start + self.batch_size]
            texts = [_document_text(c) for c in batch_chunks]
            batch_no = batches + 1
            try:
                vectors = self.provider.embed_documents(texts)
                written = await self.vector_store.upsert(
                    batch_chunks, vectors, self.provider
                )
            except (EmbeddingInputError, EmbeddingDimensionError,
                    VectorStoreError) as exc:
                raise IndexingError(
                    f"embedding/storage failed at batch {batch_no}: "
                    f"{type(exc).__name__}"
                ) from exc
            indexed += int(written)
            batches += 1

        lexical_indexed = False
        if self.bm25 is not None and total >= 0:
            self.bm25.replace_corpus(chunks)
            lexical_indexed = True

        try:
            store_count = await self.vector_store.count()
        except VectorStoreError as exc:
            raise IndexingError(f"post-index count failed: {type(exc).__name__}") from exc

        logger.info(
            "Indexed %d/%d chunks into %s (strategy=%s, batches=%d, lexical=%s)",
            indexed, total, self.vector_store.embedding_space.value,
            self.strategy.value, batches, lexical_indexed,
        )

        return IndexingResult(
            total_chunks=total,
            indexed_chunks=indexed,
            batch_count=batches,
            batch_size=self.batch_size,
            embedding_space=self.vector_store.embedding_space.value,
            strategy=self.strategy,
            store_count=store_count,
            lexical_indexed=lexical_indexed,
        )
