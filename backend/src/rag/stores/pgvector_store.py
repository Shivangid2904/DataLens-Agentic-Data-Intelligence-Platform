"""
backend/src/rag/stores/pgvector_store.py
DataLens Stage 6 — PostgreSQL pgvector store (`pgvector_bge` /
`hybrid_pgvector_bge` dense backend)

Persistence layout (created by db/init/04_rag_pgvector_schema.sql):

    rag_chunks (
        chunk_id TEXT PRIMARY KEY, doc_id TEXT, doc_type TEXT, source TEXT,
        content TEXT, "tables" TEXT[], "columns" TEXT[], metadata JSONB,
        embedding_space TEXT, embedding vector(384), updated_at TIMESTAMPTZ
    )

Security and isolation model:
  - WRITES (upsert / delete) run on the ADMIN engine (`datalens_user`).
  - READS (search / count) run on the READER engine (`datalens_reader`),
    which Stage 5 provisioned with SELECT-only privileges on rag_chunks.
  - Every SQL statement is a static SQLAlchemy `text()` template with named
    binds; user-supplied values travel exclusively as parameters.  Filter
    fragments are appended from a fixed allowlist of clause templates — never
    built from caller strings — so no injection surface exists.
  - Driver errors are never surfaced raw: failures are re-raised as
    VectorStoreError carrying only the operation name and exception class.
  - Embedding-space isolation is enforced three ways, matching the database
    CHECK constraint: the store declares `bge_small_384`, providers/chunks are
    validated against it on every write and read, and every search scopes the
    WHERE clause to that space so vectors from another space can never be
    compared.  384-d MiniLM vectors are rejected by space tag, not dimension.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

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

# Must stay in lockstep with the CHECK constraint in 04_rag_pgvector_schema.sql
# and the EmbeddingSpace enum in backend/src/rag/schemas.py.
SUPPORTED_EMBEDDING_SPACES = frozenset(
    {s.value for s in EmbeddingSpace}
)

_UPSERT_SQL = text(
    """
    INSERT INTO rag_chunks
        ("chunk_id", "doc_id", "doc_type", "source", "content",
         "tables", "columns", "metadata", "embedding_space", "embedding")
    VALUES
        (:chunk_id, :doc_id, :doc_type, :source, :content,
         :tables, :columns, CAST(:metadata AS jsonb), :embedding_space,
         CAST(:embedding AS vector))
    ON CONFLICT ("chunk_id") DO UPDATE SET
        "doc_id"          = EXCLUDED."doc_id",
        "doc_type"        = EXCLUDED."doc_type",
        "source"          = EXCLUDED."source",
        "content"         = EXCLUDED."content",
        "tables"          = EXCLUDED."tables",
        "columns"         = EXCLUDED."columns",
        "metadata"        = EXCLUDED."metadata",
        "embedding_space" = EXCLUDED."embedding_space",
        "embedding"       = EXCLUDED."embedding",
        "updated_at"      = NOW()
    """
)

_SEARCH_SELECT = """
    SELECT "chunk_id", "doc_id", "doc_type", "source", "content",
           "tables", "columns", "metadata", "embedding_space",
           1 - ("embedding" <=> CAST(:qvec AS vector)) AS similarity
    FROM rag_chunks
    WHERE "embedding_space" = :espace
"""

_ORDER_LIMIT = """
    ORDER BY "embedding" <=> CAST(:qvec AS vector)
    LIMIT :top_k
"""

_FILTER_DOC_TYPE = ' AND "doc_type" = :doc_type_filter'
_FILTER_TABLE = ' AND :table_name = ANY("tables")'
_FILTER_SOURCE = ' AND "source" = :source_filter'
_FILTER_METADATA = ' AND "metadata" @> CAST(:metadata_filter AS jsonb)'

_COUNT_SQL = text(
    'SELECT COUNT(*) FROM rag_chunks WHERE "embedding_space" = :espace'
)
_DELETE_SQL = text(
    'DELETE FROM rag_chunks WHERE "embedding_space" = :espace'
)


def _vector_literal(vector: Sequence[float]) -> str:
    """Format one vector as a pgvector text literal for a bound parameter."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


class PgVectorStore(VectorStore):
    """
    Async pgvector-backed store serving a single embedding space (BGE here).

    Args:
        admin_engine:  SQLAlchemy AsyncEngine on `datalens_user` — writes only.
        reader_engine: SQLAlchemy AsyncEngine on `datalens_reader` — reads only.
        dimension:     Served vector dimensionality (default 384).
    """

    embedding_space = EmbeddingSpace.BGE_SMALL_384

    def __init__(self, admin_engine, reader_engine, dimension: int = 384) -> None:
        self._admin_engine = admin_engine
        self._reader_engine = reader_engine
        self.dimension = dimension

    # ── Sanitised error boundary ─────────────────────────────────────────

    @staticmethod
    def _sanitised(op: str, exc: Exception) -> VectorStoreError:
        logger.debug("pgvector %s failed: %s", op, type(exc).__name__)
        return VectorStoreError(
            f"pgvector {op} failed ({type(exc).__name__}); "
            "see server logs for details."
        )

    # ── Row (de)serialisation ────────────────────────────────────────────

    def _row_to_retrieved(self, row: Sequence, rank: int) -> RetrievedChunk:
        (chunk_id, doc_id, doc_type_raw, source, content,
         tables, columns, metadata, space_raw, similarity) = row

        try:
            doc_type = DocType(doc_type_raw)
        except ValueError:
            raise VectorStoreError(
                f"Stored doc_type '{doc_type_raw}' is outside the Stage 6 taxonomy."
            ) from None

        if space_raw not in SUPPORTED_EMBEDDING_SPACES:
            raise VectorStoreError(
                "Stored embedding_space value is outside the supported allowlist."
            )

        chunk = DocumentChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            doc_type=doc_type,
            source=source,
            content=content,
            tables=list(tables or []),
            columns=list(columns or []),
            metadata=dict(metadata or {}),
            embedding_space=EmbeddingSpace(space_raw),
        )
        return RetrievedChunk(
            chunk=chunk,
            score=float(similarity),
            rank=rank,
            strategy=None,
            retriever="pgvector",
        )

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

        params: List[Dict] = []
        for chunk, vector in zip(chunks, vectors):
            if not isinstance(chunk, DocumentChunk):
                raise VectorStoreError(
                    f"upsert expects DocumentChunk, got {type(chunk).__name__}"
                )
            if chunk.embedding_space is not None and chunk.embedding_space is not self.embedding_space:
                raise EmbeddingSpaceMismatchError(
                    f"Chunk '{chunk.chunk_id}' is tagged "
                    f"'{chunk.embedding_space.value}' and cannot be stored in the "
                    f"'{self.embedding_space.value}' index."
                )
            normalised = self._validate_vector(vector, provider)
            params.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_type": chunk.doc_type.value,
                    "source": chunk.source,
                    "content": chunk.content,
                    "tables": list(chunk.tables),
                    "columns": list(chunk.columns),
                    "metadata": json.dumps(chunk.metadata or {}),
                    "embedding_space": self.embedding_space.value,
                    "embedding": _vector_literal(normalised),
                }
            )

        if not params:
            return 0

        try:
            async with self._admin_engine.begin() as conn:
                await conn.execute(_UPSERT_SQL, params)
        except (SQLAlchemyError, Exception) as exc:  # noqa: BLE001 — sanitise all
            raise self._sanitised("upsert", exc) from exc
        return len(params)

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
                self._validate_provider(provider)
                query_vec = self._validate_vector(query, provider)
            else:
                if len(query) != self.dimension:
                    raise VectorStoreError(
                        f"Query vector length {len(query)} != store dimension "
                        f"{self.dimension}."
                    )
                query_vec = l2_normalize([float(x) for x in query])

        sql = _SEARCH_SELECT
        binds: Dict[str, object] = {
            "qvec": _vector_literal(query_vec),
            "espace": self.embedding_space.value,
            "top_k": max(1, int(top_k)),
        }
        if doc_type is not None:
            binds["doc_type_filter"] = (
                doc_type.value if isinstance(doc_type, DocType) else doc_type
            )
            sql += _FILTER_DOC_TYPE
        if table_name is not None:
            binds["table_name"] = table_name
            sql += _FILTER_TABLE
        if source is not None:
            binds["source_filter"] = source
            sql += _FILTER_SOURCE
        if metadata_filter:
            binds["metadata_filter"] = json.dumps(metadata_filter)
            sql += _FILTER_METADATA
        sql += _ORDER_LIMIT

        try:
            async with self._reader_engine.connect() as conn:
                result = await conn.execute(text(sql), binds)
                rows = result.fetchall()
        except (SQLAlchemyError, Exception) as exc:  # noqa: BLE001 — sanitise all
            raise self._sanitised("search", exc) from exc

        results: List[RetrievedChunk] = []
        for position, row in enumerate(rows, start=1):
            results.append(self._row_to_retrieved(row, position))
        return results

    async def delete_by_space(self, space: EmbeddingSpace) -> int:
        if space is not self.embedding_space:
            raise EmbeddingSpaceMismatchError(
                f"pgvector store serves '{self.embedding_space.value}' only; "
                f"refused deletion request for '{space.value}'."
            )
        try:
            async with self._admin_engine.begin() as conn:
                result = await conn.execute(
                    _DELETE_SQL, {"espace": self.embedding_space.value}
                )
        except (SQLAlchemyError, Exception) as exc:  # noqa: BLE001 — sanitise all
            raise self._sanitised("delete_by_space", exc) from exc
        return int(result.rowcount or 0)

    async def count(self, space: Optional[EmbeddingSpace] = None) -> int:
        target = space or self.embedding_space
        try:
            async with self._reader_engine.connect() as conn:
                result = await conn.execute(
                    _COUNT_SQL, {"espace": target.value}
                )
                row = result.fetchone()
        except (SQLAlchemyError, Exception) as exc:  # noqa: BLE001 — sanitise all
            raise self._sanitised("count", exc) from exc
        return int(row[0]) if row else 0
