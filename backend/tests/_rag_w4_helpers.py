"""
backend/tests/_rag_w4_helpers.py
Shared offline fixtures for Wave 4 unit tests (no test_ prefix → not collected).

Everything here is mock/stub based: no model downloads, no database, no
network. Stub stores emulate the upsert/replace-by-chunk_id semantics of the
real FAISS/pgvector stores so re-index count assertions behave identically.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from backend.src.rag.embeddings import (
    BGEProvider,
    EmbeddingSpace,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    DocType,
    RetrievedChunk,
    RetrievalStrategy,
)
from backend.src.rag.stores.base import VectorStore, VectorStoreError

DIM = 384


class FakeModel:
    """Deterministic SentenceTransformer stand-in; records encode() calls."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: List[List[str]] = []

    def encode(self, texts, normalize_embeddings: bool = False, **kwargs):
        texts = list(texts)
        self.calls.append(texts)
        return [[float(i + 1)] + [0.0] * (self.dim - 1) for i, _ in enumerate(texts)]


class FailingModel(FakeModel):
    def encode(self, texts, normalize_embeddings: bool = False, **kwargs):
        from backend.src.rag.embeddings import EmbeddingDimensionError

        raise EmbeddingDimensionError("stub embedding failure")


def mini_provider(model=None) -> MiniLMProvider:
    return MiniLMProvider(model=model if model is not None else FakeModel())


def bge_provider(model=None) -> BGEProvider:
    return BGEProvider(model=model if model is not None else FakeModel())


def make_chunk(cid: str, content: str = "c", *,
               doc_type: DocType = DocType.SCHEMA_TABLE,
               tables=("invoice",), columns=("invoice.total",),
               source: str = "chinook_schema_docs.json",
               metadata: Optional[Dict] = None) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id=cid,
        doc_type=doc_type,
        source=source,
        content=content,
        tables=list(tables),
        columns=list(columns),
        metadata=dict(metadata or {}),
    )


def stub_hit(chunk: DocumentChunk, score: float, rank: int,
             retriever: str = "stub") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=chunk, score=score, rank=rank, strategy=None, retriever=retriever,
    )


class StubVectorStore(VectorStore):
    """
    In-memory VectorStore double recording every interaction.

    Emulates store semantics needed by Wave 4 assertions:
      - upsert records (chunk_ids, vectors, provider_space) per batch and
        de-duplicates stored IDs by chunk_id (mirrors FAISS row replacement
        and the pgvector chunk_id primary-key upsert), so `count()` reflects
        unique indexed chunks, never appended duplicates.
      - search records the full kwarg set and returns preset RetrievedChunk
        hits (optionally truncated to top_k by the caller under test).
      - delete_by_space enforces single-space deletion like the real stores.
    """

    def __init__(self, space: EmbeddingSpace, *, dimension: int = DIM,
                 results: Optional[Sequence[RetrievedChunk]] = None,
                 count_value: Optional[int] = None,
                 raise_on_search: bool = False,
                 raise_on_upsert: bool = False,
                 search_retriever: str = "faiss") -> None:
        self.embedding_space = space
        self.dimension = dimension
        self.results: List[RetrievedChunk] = list(results or [])
        self.count_value = count_value
        self.raise_on_search = raise_on_search
        self.raise_on_upsert = raise_on_upsert
        self.search_retriever = search_retriever

        self.upsert_batches: List[Dict] = []
        self.search_calls: List[Dict] = []
        self.count_calls: int = 0
        self.delete_calls: List[str] = []
        self._ids: List[str] = []
        self._payloads: Dict[str, DocumentChunk] = {}

    # ── contract ─────────────────────────────────────────────────────────

    async def upsert(self, chunks, vectors, provider) -> int:
        if self.raise_on_upsert:
            raise VectorStoreError("stub upsert failure")
        self.upsert_batches.append(
            {
                "chunk_ids": [c.chunk_id for c in chunks],
                "vectors": [list(v) for v in vectors],
                "provider_space": provider.embedding_space.value,
                "provider_dimension": provider.dimension,
            }
        )
        for chunk in chunks:
            if chunk.chunk_id not in self._payloads:
                self._ids.append(chunk.chunk_id)
            self._payloads[chunk.chunk_id] = chunk
        return len(list(chunks))

    async def search(self, query, top_k: int = 5, provider=None,
                     doc_type=None, table_name=None, source=None,
                     metadata_filter=None) -> List[RetrievedChunk]:
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "provider": provider,
                "doc_type": doc_type,
                "table_name": table_name,
                "source": source,
                "metadata_filter": metadata_filter,
            }
        )
        if self.raise_on_search:
            raise VectorStoreError("stub search failure")
        hits = [
            RetrievedChunk(
                chunk=h.chunk, score=h.score, rank=i + 1,
                strategy=None, retriever=self.search_retriever,
            )
            for i, h in enumerate(self.results)
        ]
        return hits

    async def delete_by_space(self, space) -> int:
        if space is not self.embedding_space:
            raise EmbeddingSpaceMismatchError(
                f"stub store serves '{self.embedding_space.value}' only"
            )
        self.delete_calls.append(space.value)
        removed = len(self._ids)
        self._ids.clear()
        self._payloads.clear()
        self.results.clear()
        return removed

    async def count(self, space=None) -> int:
        self.count_calls += 1
        if self.count_value is not None:
            return self.count_value
        return len(self._ids)

    # ── test-only accessors ───────────────────────────────────────────────

    @property
    def stored_ids(self) -> List[str]:
        return list(self._ids)

    def stored_chunk(self, cid: str) -> Optional[DocumentChunk]:
        return self._payloads.get(cid)


class FakeBM25:
    """BM25Retriever double recording search kwargs; returns preset hits."""

    def __init__(self, results: Optional[Sequence[RetrievedChunk]] = None) -> None:
        self.results = list(results or [])
        self.calls: List[Dict] = []
        self.replaced: List[List[str]] = []
        self.corpus_size = 0

    def search(self, query, top_k: int = 5, doc_type=None,
               table_name=None, source=None) -> List[RetrievedChunk]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "doc_type": doc_type,
                "table_name": table_name,
                "source": source,
            }
        )
        return [
            RetrievedChunk(
                chunk=h.chunk, score=h.score, rank=i + 1,
                strategy=None, retriever="bm25",
            )
            for i, h in enumerate(self.results[: max(1, top_k)])
        ]

    def replace_corpus(self, chunks) -> None:
        self.replaced.append([c.chunk_id for c in chunks])
        self.corpus_size = len(list(chunks))

    def chunk_ids(self) -> List[str]:
        return list(self.replaced[-1]) if self.replaced else []


class CorpusStub:
    """Minimal corpus double: only `.chunks` is consumed by the indexer."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self.chunks = list(chunks)


STRATEGY_BY_LABEL = {
    "faiss_minilm": RetrievalStrategy.FAISS_MINILM,
    "pgvector_bge": RetrievalStrategy.PGVECTOR_BGE,
    "hybrid_pgvector_bge": RetrievalStrategy.HYBRID_PGVECTOR_BGE,
}
