"""
backend/src/rag/bm25_retriever.py
DataLens Stage 6 — Reusable BM25 adapter over DocumentChunk

Wraps rank-bm25's BM25Okapi for the Stage 6 retrieval stack:

  - Corpus units are `DocumentChunk` (not the legacy pipeline Chunk).
  - Tokenisation is REUSED from backend/src/rag/lexical_retriever.py — the
    same lowercase/punctuation-splitting/identifier-splitting behaviour that
    the legacy baseline relies on.  snake_case identifiers such as
    ``invoice_line`` and ``customer_id`` split into their component words
    (``invoice``, ``line`` / ``customer``, ``id``), which is exactly the
    lexical signal BM25 wants; hyphenated compounds are preserved.
  - Results are `RetrievedChunk` objects (common retrieval schema), with
    `retriever='bm25'`, sequential 1-based ranks and strategy left unset —
    the unified retriever assigns the executing strategy.
  - Ranking is deterministic: ties break by ascending chunk_id.

The legacy `LexicalRetriever` is untouched and remains in service for the
FAISS baseline pipeline; this adapter exists because that class is typed
against the legacy Chunk model (page provenance, mutable .score attribute)
which pydantic DocumentChunk cannot satisfy.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from rank_bm25 import BM25Okapi

# Tokenizer reused from the legacy lexical retriever (single source of truth).
from backend.src.rag.lexical_retriever import _tokenize as tokenize_for_bm25  # noqa: N813

from backend.src.rag.schemas import (
    DocumentChunk,
    DocType,
    RetrievedChunk,
)


class BM25Retriever:
    """
    BM25Okapi lexical retriever over a fixed corpus of DocumentChunk objects.

    The searchable text for each chunk is a blob combining content and the
    metadata terms users realistically query with: table names, column
    qualifiers, the doc-type tag and the source filename.  This lets a query
    such as ``invoice`` match the invoice schema chunk via its table tag even
    when the prose uses a different wording.

    Args:
        chunks: Corpus chunks.  May be empty — search() then returns [].
        k1, b, epsilon: BM25Okapi parameters (defaults match the legacy
            lexical retriever for behavioural parity).
    """

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self._reset(chunks)

    def _reset(self, chunks: Sequence[DocumentChunk]) -> None:
        """(Re)build index state from `chunks`, replacing any prior corpus.

        Shared by the constructor and replace_corpus() so a full re-index is a
        deterministic rebuild — never an append — and therefore can never
        duplicate chunk IDs.
        """
        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError(
                    f"All corpus elements must be DocumentChunk instances; "
                    f"got {type(chunk).__name__} at index {i}."
                )

        self.chunks: List[DocumentChunk] = list(chunks)

        self._tokenized_corpus: List[List[str]] = [
            tokenize_for_bm25(self._searchable_text(c)) for c in self.chunks
        ]
        self._bm25: Optional[BM25Okapi] = None
        if self.chunks:
            self._bm25 = BM25Okapi(
                self._tokenized_corpus, k1=self.k1, b=self.b, epsilon=self.epsilon
            )

    def replace_corpus(self, chunks: Sequence[DocumentChunk]) -> None:
        """
        Deterministically rebuild the lexical index over `chunks`.

        Stage 6 indexer lifecycle hook: repeated corpus re-indexes swap the
        underlying corpus atomically instead of appending documents, so the
        BM25 index stays consistent with the vector-store corpus and
        duplicate chunk IDs remain impossible.
        """
        self._reset(chunks)

    def chunk_ids(self) -> List[str]:
        """Corpus chunk IDs in current index order (diagnostics/tests)."""
        return [c.chunk_id for c in self.chunks]

    # ── Corpus text assembly ──────────────────────────────────────────────

    @staticmethod
    def _searchable_text(chunk: DocumentChunk) -> str:
        parts = [chunk.content]
        parts.extend(chunk.tables)
        parts.extend(chunk.columns)
        parts.append(chunk.doc_type.value)
        parts.append(chunk.source)
        return " ".join(p for p in parts if p)

    # ── Public interface ─────────────────────────────────────────────────

    @property
    def corpus_size(self) -> int:
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: Optional[DocType] = None,
        table_name: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Rank corpus chunks against `query`, optionally pre-filtered.

        Args:
            query: Free-text query; empty/whitespace returns [].
            top_k: Maximum results; clamped to [1, eligible corpus size].
            doc_type: Restrict candidates to this document type.
            table_name: Restrict candidates whose `tables` list contains this
                table (schema chunks carry their own table; examples and
                glossary entries list every table they touch).
            source: Restrict candidates to this corpus source filename.

        Returns:
            RetrievedChunk list sorted by BM25 score descending with
            deterministic chunk_id tie-breaking; only strictly positive
            scores are returned (matching the legacy retriever's stance that
            zero/negative BM25 signal carries no lexical evidence).
        """
        if not self.chunks or self._bm25 is None:
            return []
        if not isinstance(query, str) or not query.strip():
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        eligible_indices = [
            i for i, c in enumerate(self.chunks)
            if self._passes_filters(c, doc_type, table_name, source)
        ]
        if not eligible_indices:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)

        scored = [
            (float(raw_scores[i]), self.chunks[i].chunk_id, i)
            for i in eligible_indices
            if float(raw_scores[i]) > 0.0
        ]
        # Deterministic ordering: score desc, then chunk_id asc.
        scored.sort(key=lambda t: (-t[0], t[1]))

        effective_k = min(max(1, top_k), len(scored))
        results: List[RetrievedChunk] = []
        for position, (score, _cid, idx) in enumerate(scored[:effective_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    score=score,
                    rank=position,
                    strategy=None,
                    retriever="bm25",
                )
            )
        return results

    # ── Filter evaluation ────────────────────────────────────────────────

    @staticmethod
    def _passes_filters(
        chunk: DocumentChunk,
        doc_type: Optional[DocType],
        table_name: Optional[str],
        source: Optional[str],
    ) -> bool:
        if doc_type is not None and chunk.doc_type is not doc_type:
            return False
        if table_name is not None and table_name not in chunk.tables:
            return False
        if source is not None and chunk.source != source:
            return False
        return True
