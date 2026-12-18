"""
backend/src/rag/stores/faiss_store.py
DataLens Stage 6 — FAISS vector store adapter (`faiss_minilm` strategy backend)

This is an ADAPTER implementing the Stage 6 VectorStore contract.  It is a
separate implementation from the legacy `backend/src/baseline/qa_engine.py`
pipeline, which remains untouched and operational; nothing here replaces or
mutates the legacy baseline.

Backend properties:
  - FAISS `IndexFlatIP` (inner product over L2-normalised vectors == cosine
    similarity), matching the legacy baseline's index choice.
  - Serves the `minilm_384` embedding space ONLY.  Any provider tagged with
    another space (e.g. `bge_small_384`) is rejected on both the write and
    read paths, even though BGE is also 384-dimensional.
  - DocumentChunk metadata is held in Python structures keyed by chunk_id and
    never inside the FAISS index; the index stores pure vectors and the store
    keeps a stable chunk_id ↔ row-position mapping.  Upserting an existing
    chunk_id replaces its vector in place (stable IDs, no duplicates), so
    re-indexing a document never accumulates stale rows.
  - `delete_by_space(minilm_384)` clears the store (the store is single-space)
    and rebuilds an empty index, enabling full re-index workflows.
  - Metadata filters (doc_type / table_name / source / metadata containment)
    are applied to the candidate rows before ranking, then candidates are
    ordered by similarity descending with ascending chunk_id tie-breaking, so
    results are fully deterministic for identical inputs.
  - Empty store, empty query and zero-candidate filter sets all return [].
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from backend.src.rag.embeddings import (
    EmbeddingInputError,
    EmbeddingProvider,
    EmbeddingSpaceMismatchError,
    l2_normalize,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    DocType,
    EmbeddingSpace,
    RetrievedChunk,
)
from backend.src.rag.stores.base import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)


class FaissVectorStore(VectorStore):
    """
    In-process FAISS IndexFlatIP store over DocumentChunk metadata.

    Args:
        dimension: Vector dimensionality of the served space (default 384,
            matching all-MiniLM-L6-v2).  Kept explicit so a mismatching
            provider is rejected by dimension as well as by space tag.
    """

    embedding_space = EmbeddingSpace.MINILM_384

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        # chunk_id -> row position (dense; tombstones removed eagerly)
        self._id_to_row: Dict[str, int] = {}
        # row position -> chunk (metadata sidecar, parallel to the index rows)
        self._rows: List[DocumentChunk] = []
        # row position -> normalised vector (np.float32) — kept alongside so
        # upserts can replace rows and rebuild the index deterministically.
        self._vectors: List[np.ndarray] = []
        self._index: "faiss.IndexFlatIP" = faiss.IndexFlatIP(dimension)

    # ── Internal index maintenance ────────────────────────────────────────

    def _rebuild_index(self) -> None:
        """Rebuild the flat index from current rows (cheap at corpus scale)."""
        self._index = faiss.IndexFlatIP(self.dimension)
        if self._vectors:
            matrix = np.vstack([np.asarray(v, dtype=np.float32) for v in self._vectors])
            faiss.normalize_L2(matrix)
            self._index.add(matrix)

    # ── VectorStore contract ─────────────────────────────────────────────

    async def upsert(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        provider: EmbeddingProvider,
    ) -> int:
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"upsert received {len(chunks)} chunks but {len(vectors)} vectors"
            )
        self._validate_provider(provider)
        if provider.dimension != self.dimension:
            raise VectorStoreError(
                f"Provider dimension {provider.dimension} does not match store "
                f"dimension {self.dimension}."
            )

        normalised: List[List[float]] = [
            self._validate_vector(v, provider) for v in vectors
        ]

        written = 0
        for chunk, vec in zip(chunks, normalised):
            if not isinstance(chunk, DocumentChunk):
                raise VectorStoreError(
                    f"upsert expects DocumentChunk, got {type(chunk).__name__}"
                )
            row = self._id_to_row.get(chunk.chunk_id)
            arr = np.asarray(vec, dtype=np.float32)
            if row is None:
                row = len(self._rows)
                self._id_to_row[chunk.chunk_id] = row
                self._rows.append(chunk)
                self._vectors.append(arr)
            else:
                # Stable chunk id: replace payload in place, never duplicate.
                self._rows[row] = chunk
                self._vectors[row] = arr
            written += 1

        if written:
            self._rebuild_index()
        return written

    async def search(
        self,
        query,
        top_k: int = 5,
        provider: Optional[EmbeddingProvider] = None,
        doc_type=None,
        table_name: Optional[str] = None,
        source: Optional[str] = None,
        metadata_filter: Optional[Dict] = None,
    ) -> List[RetrievedChunk]:
        if isinstance(query, str):
            if provider is None:
                raise VectorStoreError(
                    "A provider is required to embed string queries"
                )
            self._validate_provider(provider)
            if not query.strip():
                return []
            try:
                query_vec = self._resolve_query_vector(query, provider)
            except EmbeddingInputError as exc:
                raise VectorStoreError(str(exc)) from exc
        else:
            if provider is not None:
                # Vector path still validates space when a provider is given.
                self._validate_provider(provider)
                query_vec = self._validate_vector(query, provider)
            else:
                if len(query) != self.dimension:
                    raise VectorStoreError(
                        f"Query vector length {len(query)} != store dimension "
                        f"{self.dimension}."
                    )
                query_vec = l2_normalize([float(x) for x in query])

        if not self._rows:
            return []

        # Candidate filtering happens BEFORE ranking.
        eligible_rows = [
            row for row, chunk in enumerate(self._rows)
            if self._passes_filters(chunk, doc_type, table_name, source, metadata_filter)
        ]
        if not eligible_rows:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(q)

        probe_k = min(max(top_k, 1) * 4, len(self._rows))
        scores, positions = self._index.search(q, probe_k)

        scored: List[Tuple[float, str, int]] = []
        for score, pos in zip(scores[0].tolist(), positions[0].tolist()):
            if pos < 0:
                continue
            if int(pos) not in eligible_rows:
                continue
            if score <= 0.0:
                continue  # no positive similarity evidence for this candidate
            scored.append((float(score), self._rows[int(pos)].chunk_id, int(pos)))
        if not scored:
            return []

        scored.sort(key=lambda t: (-t[0], t[1]))
        effective_k = min(max(1, top_k), len(scored))

        results: List[RetrievedChunk] = []
        for position, (score, _cid, row) in enumerate(scored[:effective_k], start=1):
            results.append(
                RetrievedChunk(
                    chunk=self._rows[row],
                    score=score,
                    rank=position,
                    strategy=None,
                    retriever="faiss",
                )
            )
        return results

    async def delete_by_space(self, space: EmbeddingSpace) -> int:
        if space is not self.embedding_space:
            raise EmbeddingSpaceMismatchError(
                f"FAISS store serves '{self.embedding_space.value}' only; "
                f"refused deletion request for '{space.value}'."
            )
        removed = len(self._rows)
        self._id_to_row.clear()
        self._rows.clear()
        self._vectors.clear()
        self._rebuild_index()
        return removed

    async def count(self, space: Optional[EmbeddingSpace] = None) -> int:
        if space is not None and space is not self.embedding_space:
            return 0
        return len(self._rows)

    # ── Filter evaluation ────────────────────────────────────────────────

    @staticmethod
    def _passes_filters(
        chunk: DocumentChunk,
        doc_type,
        table_name: Optional[str],
        source: Optional[str],
        metadata_filter: Optional[Dict],
    ) -> bool:
        if doc_type is not None:
            expected = doc_type.value if isinstance(doc_type, DocType) else doc_type
            if chunk.doc_type.value != expected:
                return False
        if table_name is not None and table_name not in chunk.tables:
            return False
        if source is not None and chunk.source != source:
            return False
        if metadata_filter:
            for key, value in metadata_filter.items():
                if chunk.metadata.get(key) != value:
                    return False
        return True
