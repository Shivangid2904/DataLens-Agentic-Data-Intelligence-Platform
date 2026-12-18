"""
backend/tests/test_rag_pgvector_integration.py
DataLens Stage 6 Wave 3 — Live pgvector integration tests.

All tests are marked `postgres` and require:
  • the DataLens Docker Compose stack running (postgres healthy),
  • rag_chunks applied via scripts/apply_rag_schema.sh,
  • POSTGRES_* and POSTGRES_READER_* environment variables exported.

Run inside the backend container (host cannot reach postgres:5432):
    pytest -m postgres backend/tests/test_rag_pgvector_integration.py

Skip with: pytest -m "not postgres"
"""
from __future__ import annotations

import pytest

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.src.db.config import PostgresConfig
from backend.src.db.engine import (
    dispose_engines,
    get_admin_engine,
    get_reader_engine,
)
from backend.src.rag.embeddings import (
    BGEProvider,
    EmbeddingDimensionError,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
)
from backend.src.rag.schemas import DocumentChunk, DocType, EmbeddingSpace
from backend.src.rag.stores.pgvector_store import PgVectorStore

pytestmark = pytest.mark.postgres

DIM = 384

EXPECTED_INDEXES = {
    "idx_rag_chunks_embedding_hnsw",
    "idx_rag_chunks_embedding_space",
    "idx_rag_chunks_doc_type",
    "idx_rag_chunks_metadata_gin",
}

CHINOOK_COUNTS = {
    "artist": 275, "invoice": 412, "invoiceline": 2240,
}


# ── Fixtures ─────────────────────────────────────────────────────────────────

class _FakeEncodeModel:
    """Deterministic model stand-in — no downloads inside the container."""

    def encode(self, texts, normalize_embeddings: bool = False, **kwargs):
        return [[1.0] + [0.0] * (DIM - 1) for _ in texts]


def bge_provider() -> BGEProvider:
    return BGEProvider(model=_FakeEncodeModel())


def mini_provider() -> MiniLMProvider:
    return MiniLMProvider(model=_FakeEncodeModel())


def basis(i: int) -> list:
    vec = [0.0] * DIM
    vec[i] = 1.0
    return vec


def angled(first: float, second: float) -> list:
    vec = [0.0] * DIM
    vec[0] = first
    vec[1] = second
    return vec


def make_chunk(cid: str, content: str = "c", *,
               doc_type: DocType = DocType.SQL_EXAMPLE,
               tables=("invoice",), source="nl_to_sql_examples.json",
               metadata=None) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id=cid,
        doc_type=doc_type,
        source=source,
        content=content,
        tables=list(tables),
        columns=["invoice.total"],
        metadata=dict(metadata or {}),
    )


@pytest.fixture(scope="module")
def cfg() -> PostgresConfig:
    config = PostgresConfig.from_env()
    if not config.enabled:
        pytest.skip("PostgreSQL not configured — export POSTGRES_* variables.")
    if not config.reader_dsn:
        pytest.skip("Reader DSN missing — export POSTGRES_READER_PASSWORD.")
    return config


@pytest.fixture(scope="module")
def store(cfg) -> PgVectorStore:
    admin = get_admin_engine(cfg)
    reader = get_reader_engine(cfg)
    s = PgVectorStore(admin_engine=admin, reader_engine=reader)
    # Both the initial partition reset and final teardown run as async tests
    # (test_aa_reset_partition / test_zz_cleanup_partition) so every engine
    # connection binds to pytest-asyncio's single module-scoped event loop.
    yield s


# ── Initial partition reset (first async test on the module loop) ───────────

async def test_aa_reset_partition(store):
    await store.delete_by_space(EmbeddingSpace.BGE_SMALL_384)
    assert await store.count() == 0


# ── 1. Extension / 2. table / 3. indexes ────────────────────────────────────

async def _admin_scalar(store: PgVectorStore, sql: str) -> object:
    async with store._admin_engine.connect() as conn:
        result = await conn.execute(text(sql))
        row = result.fetchone()
        return row[0]


async def test_pgvector_extension_available(store):
    n = await _admin_scalar(store, "SELECT COUNT(*) FROM pg_extension WHERE extname = 'vector'")
    assert int(n) >= 1


async def test_rag_chunks_table_exists(store):
    oid = await _admin_scalar(store, "SELECT to_regclass('public.rag_chunks')")
    assert oid is not None and str(oid).endswith("rag_chunks")


async def test_hnsw_and_metadata_indexes_exist(store):
    names = set()
    async with store._admin_engine.connect() as conn:
        result = await conn.execute(
            text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
                 "AND tablename = 'rag_chunks'")
        )
        names = {row[0] for row in result.fetchall()}
    missing = EXPECTED_INDEXES - names
    assert not missing, f"missing indexes: {sorted(missing)}"


async def test_embedding_space_check_constraint_exists(store):
    n = await _admin_scalar(
        store,
        "SELECT COUNT(*) FROM pg_constraint "
        "WHERE conname = 'rag_chunks_embedding_space_check' "
        "AND conrelid = 'rag_chunks'::regclass",
    )
    assert int(n) >= 1


# ── 4. Admin write path ──────────────────────────────────────────────────────

async def test_admin_upsert_and_update(store):
    provider = bge_provider()
    a = make_chunk("sql_example_ex01", "Question: v1", metadata={"question": "v1"})
    b = make_chunk("business_glossary_revenue", "Revenue definition",
                   doc_type=DocType.GLOSSARY,
                   source="business_glossary.json", tables=("invoice",))
    written = await store.upsert([a, b], [basis(0), angled(0.6, 0.8)], provider)
    assert written == 2
    assert await store.count() == 2

    # Re-index the same chunk_id with new content — row count must not grow.
    a2 = make_chunk("sql_example_ex01", "Question: v2", metadata={"question": "v2"})
    written = await store.upsert([a2], [basis(0)], provider)
    assert written == 1
    assert await store.count() == 2


# ── 5/6. Reader read path and write denial ──────────────────────────────────

async def test_reader_engine_used_for_search(store):
    provider = bge_provider()
    hits = await store.search(basis(0), top_k=5, provider=provider)
    assert hits
    assert all(h.retriever == "pgvector" for h in hits)


async def test_reader_cannot_write(store):
    reader = store._reader_engine
    async with reader.connect() as conn:
        with pytest.raises(SQLAlchemyError):
            await conn.execute(
                text("INSERT INTO rag_chunks (chunk_id, doc_id, doc_type, source, "
                     'content, "tables", "columns", metadata, embedding_space, '
                     "embedding) VALUES ('x','x','schema_table','s','c','{}','{}',"
                     "'{}'::jsonb,'bge_small_384', "
                     "CAST(:v AS vector))"),
                {"v": "[" + ",".join(["0.0"] * DIM) + "]"},
            )
        with pytest.raises(SQLAlchemyError):
            await conn.execute(
                text("UPDATE rag_chunks SET content = 'tamper' WHERE chunk_id = 'sql_example_ex01'")
            )
        with pytest.raises(SQLAlchemyError):
            await conn.execute(text("DELETE FROM rag_chunks"))


# ── 7/8. Vector roundtrip and cosine ordering ───────────────────────────────

async def test_bge_vectors_stored_and_retrieved(store):
    provider = bge_provider()
    hits = await store.search(basis(0), top_k=5, provider=provider)
    assert hits
    hit = next(h for h in hits if h.chunk.chunk_id == "sql_example_ex01")
    assert hit.chunk.embedding_space is EmbeddingSpace.BGE_SMALL_384
    assert hit.chunk.content == "Question: v2"
    assert hit.chunk.metadata == {"question": "v2"}
    assert hit.chunk.tables == ["invoice"]
    assert hit.chunk.columns == ["invoice.total"]
    assert hit.chunk.doc_type is DocType.SQL_EXAMPLE


async def test_cosine_similarity_ordering(store):
    provider = bge_provider()
    aligned = make_chunk("sql_example_aligned", "aligned")
    partial = make_chunk("sql_example_partial", "partial")
    orthogonal = make_chunk("sql_example_orthogonal", "orthogonal")
    opposed = make_chunk("sql_example_opposed", "opposed")
    await store.upsert(
        [aligned, partial, orthogonal, opposed],
        [basis(0), angled(0.6, 0.8), basis(1), [-x for x in basis(0)]],
        provider,
    )
    hits = await store.search(basis(0), top_k=4, provider=provider)
    order = [h.chunk.chunk_id for h in hits]
    assert order.index("sql_example_aligned") < order.index("sql_example_partial")
    if "sql_example_orthogonal" in order:
        assert order.index("sql_example_partial") < order.index("sql_example_orthogonal")
    if "sql_example_opposed" in order:
        assert order[-1] == "sql_example_opposed"
    scores = [h.score for h in hits if h.chunk.chunk_id in
              ("sql_example_aligned", "sql_example_partial")]
    assert scores == sorted(scores, reverse=True)


# ── 9. Metadata filters ─────────────────────────────────────────────────────

async def test_metadata_filters(store):
    provider = bge_provider()
    by_type = await store.search(
        basis(0), top_k=10, provider=provider, doc_type=DocType.GLOSSARY
    )
    assert by_type and all(
        h.chunk.doc_type is DocType.GLOSSARY for h in by_type
    )
    assert all(h.chunk.source == "business_glossary.json" for h in by_type)

    by_table = await store.search(
        basis(0), top_k=10, provider=provider, table_name="invoice"
    )
    assert by_table and all("invoice" in h.chunk.tables for h in by_table)

    by_meta = await store.search(
        basis(0), top_k=10, provider=provider, metadata_filter={"question": "v2"}
    )
    assert [h.chunk.chunk_id for h in by_meta] == ["sql_example_ex01"]

    assert await store.search(
        basis(0), top_k=5, provider=provider, source="nope.json"
    ) == []


# ── 10. Cross-space rejection ────────────────────────────────────────────────

async def test_cross_space_queries_rejected(store):
    mini = mini_provider()
    with pytest.raises(EmbeddingSpaceMismatchError):
        await store.upsert([make_chunk("c")], [basis(0)], mini)
    with pytest.raises(EmbeddingSpaceMismatchError):
        await store.search("query", top_k=3, provider=mini)
    with pytest.raises(EmbeddingSpaceMismatchError):
        await store.delete_by_space(EmbeddingSpace.MINILM_384)


async def test_invalid_vector_dimension_rejected(store):
    provider = bge_provider()
    with pytest.raises(EmbeddingDimensionError):
        await store.upsert([make_chunk("c")], [[0.0] * 8], provider)


# ── 11. Deletion and re-indexing ─────────────────────────────────────────────

async def test_delete_and_reindex(store):
    provider = bge_provider()
    assert await store.count() >= 1
    removed = await store.delete_by_space(EmbeddingSpace.BGE_SMALL_384)
    assert removed >= 1
    assert await store.count() == 0
    assert await store.search(basis(0), top_k=3, provider=provider) == []

    again = make_chunk("sql_example_after_reindex", "rebuilt")
    await store.upsert([again], [basis(0)], provider)
    hits = await store.search(basis(0), top_k=3, provider=provider)
    assert [h.chunk.chunk_id for h in hits] == ["sql_example_after_reindex"]


# ── 12. Chinook integrity ────────────────────────────────────────────────────

async def test_chinook_tables_and_data_intact(store):
    for table, expected in CHINOOK_COUNTS.items():
        n = await _admin_scalar(store, f"SELECT COUNT(*) FROM {table}")
        assert int(n) == expected, f"{table}: {n} != {expected}"


# ── Final cleanup (runs on the same module-scoped loop as every test) ───────

async def test_zz_cleanup_partition(store):
    provider = bge_provider()
    removed = await store.delete_by_space(EmbeddingSpace.BGE_SMALL_384)
    assert removed >= 0
    assert await store.count() == 0
    assert await store.search(basis(0), top_k=3, provider=provider) == []
    await dispose_engines()
