"""
backend/tests/test_rag_vector_stores.py
DataLens Stage 6 Wave 3 â€” Offline unit tests for vector stores.

The FAISS store is exercised against a real in-process faiss IndexFlatIP
(cheap at 384 dimensions); the PostgreSQL store is exercised entirely against
mocked async engines so no database, network or model download is touched.
"""

from __future__ import annotations

import pytest

from backend.src.rag.embeddings import (
    BGEProvider,
    EmbeddingDimensionError,
    EmbeddingSpaceMismatchError,
    MiniLMProvider,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    DocType,
    EmbeddingSpace,
    RetrievalStrategy,
    RetrievedChunk,
)
from backend.src.rag.stores.base import VectorStore, VectorStoreError
from backend.src.rag.stores.faiss_store import FaissVectorStore
from backend.src.rag.stores.pgvector_store import PgVectorStore

DIM = 384


# â”€â”€ Fixtures and helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class FakeModel:
    """Deterministic stand-in for SentenceTransformer (no downloads)."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.calls: list = []

    def encode(self, texts, normalize_embeddings: bool = False, **kwargs):
        texts = list(texts)
        self.calls.append(texts)
        return [[float(i + 1)] + [0.0] * (self.dim - 1) for i, _ in enumerate(texts)]


def mini_provider() -> MiniLMProvider:
    return MiniLMProvider(model=FakeModel(DIM))


def bge_provider() -> BGEProvider:
    return BGEProvider(model=FakeModel(DIM))


def basis(i: int, scale: float = 1.0) -> list:
    vec = [0.0] * DIM
    vec[i] = scale
    return vec


def angled(first: float, second: float) -> list:
    """A unit vector with only two non-zero components (both positive)."""
    vec = [0.0] * DIM
    vec[0] = first
    vec[1] = second
    # Provided vectors are L2-normalised by the store anyway; keep values small
    # so normalisation is a no-op scale change only.
    return vec


def chunk(
    cid: str,
    content: str = "c",
    *,
    doc_type: DocType = DocType.SCHEMA_TABLE,
    tables: list | None = None,
    columns: list | None = None,
    source: str = "chinook_schema_docs.json",
    metadata: dict | None = None,
    embedding_space: EmbeddingSpace | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=cid,
        doc_id=cid,
        doc_type=doc_type,
        source=source,
        content=content,
        tables=list(tables or []),
        columns=list(columns or []),
        metadata=dict(metadata or {}),
        embedding_space=embedding_space,
    )


# â”€â”€ PostgreSQL engine mocks â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class _ConnMock:
    def __init__(self, results=None, rowcount: int = 0, fetchall_rows=None,
                 fetchone_row=None) -> None:
        self.executed: list = []          # (sql_text, params)
        self._results = results or []
        self._fetchall_rows = fetchall_rows or []
        self._fetchone_row = fetchone_row
        self.rowcount = rowcount

    async def execute(self, stmt, params=None):
        self.executed.append((stmt.text if hasattr(stmt, "text") else str(stmt), params))

        class _Result:
            pass

        result = _Result()
        result.fetchall = lambda: list(self._fetchall_rows)
        result.fetchone = lambda: self._fetchone_row
        result.rowcount = self.rowcount
        return result


class _EngineMock:
    """Async engine mock exposing begin() or connect() context managers."""

    def __init__(self, conn: _ConnMock, *, use_begin: bool) -> None:
        self._conn = conn
        self._use_begin = use_begin
        self.conn = conn

    def _cm(self):
        outer = self

        class _CM:
            async def __aenter__(self):
                return outer._conn

            async def __aexit__(self, *exc):
                return False

        return _CM()

    def begin(self):
        assert self._use_begin, "begin() invoked on a reader-style engine mock"
        return self._cm()

    def connect(self):
        assert not self._use_begin, "connect() invoked on an admin-style engine mock"
        return self._cm()


def pg_store_mock(rowcount: int = 0, fetchall_rows=None, fetchone_row=None):
    """Build a PgVectorStore over captured-call engine mocks."""
    admin_conn = _ConnMock(rowcount=rowcount)
    reader_conn = _ConnMock(
        fetchall_rows=fetchall_rows, fetchone_row=fetchone_row
    )
    admin = _EngineMock(admin_conn, use_begin=True)
    reader = _EngineMock(reader_conn, use_begin=False)
    store = PgVectorStore(admin_engine=admin, reader_engine=reader)
    return store, admin_conn, reader_conn


def search_row(cid: str, similarity: float, *, doc_type="schema_table",
               tables=("invoice",), metadata=None, source="nl_to_sql_examples.json",
               content="Question: q", doc_id=None, space="bge_small_384"):
    return (
        cid, doc_id or cid, doc_type, source, content,
        list(tables), ["invoice.total"], dict(metadata or {}), space, similarity,
    )


# â”€â”€ FAISS store tests â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestFaissVectorStore:
    @pytest.fixture()
    def store(self) -> FaissVectorStore:
        return FaissVectorStore()

    def test_empty_store_search_returns_empty(self, store):
        import asyncio

        assert asyncio.run(
            store.search(basis(0), top_k=5)
        ) == []

    def test_upsert_and_search(self, store):
        import asyncio

        provider = mini_provider()
        a = chunk("schema_table_invoice", "invoice header")
        b = chunk("sql_example_ex01", "revenue query",
                  doc_type=DocType.SQL_EXAMPLE, source="nl_to_sql_examples.json")
        written = asyncio.run(
            store.upsert([a, b], [basis(0), basis(1)], provider)
        )
        assert written == 2

        results = asyncio.run(
            store.search(basis(0), top_k=5, provider=provider)
        )
        assert [r.chunk.chunk_id for r in results] == ["schema_table_invoice"]

    def test_top_k_respected(self, store):
        import asyncio

        provider = mini_provider()
        chunks = [chunk(f"c{i}") for i in range(4)]
        vectors = [
            angled(0.9 - 0.2 * i, 0.1 + 0.2 * i) for i in range(4)
        ]
        asyncio.run(
            store.upsert(chunks, vectors, provider)
        )
        results = asyncio.run(
            store.search(basis(0), top_k=2, provider=provider)
        )
        assert len(results) == 2
        assert [r.rank for r in results] == [1, 2]

    def test_metadata_filters(self, store):
        import asyncio

        provider = mini_provider()
        target = chunk(
            "schema_table_invoice", "billing",
            doc_type=DocType.SCHEMA_TABLE, tables=["invoice"], source="s1.json",
        )
        other = chunk(
            "sql_example_ex99", "revenue",
            doc_type=DocType.SQL_EXAMPLE, tables=["customer"], source="s2.json",
        )
        asyncio.run(
            store.upsert([target, other], [basis(0), angled(0.5, 0.5)], provider)
        )
        loop = asyncio.new_event_loop()

        by_type = loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider,
                         doc_type=DocType.SQL_EXAMPLE)
        )
        assert [r.chunk.chunk_id for r in by_type] == ["sql_example_ex99"]

        by_table = loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider, table_name="invoice")
        )
        assert [r.chunk.chunk_id for r in by_table] == ["schema_table_invoice"]

        by_source = loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider, source="s1.json")
        )
        assert [r.chunk.chunk_id for r in by_source] == ["schema_table_invoice"]

        by_meta = loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider,
                         metadata_filter={"k": "v"})
        )
        assert by_meta == []

    def test_stable_chunk_ids_on_reupsert(self, store):
        import asyncio

        provider = mini_provider()
        a = chunk("schema_table_artist", "v1")
        loop = asyncio.new_event_loop()
        loop.run_until_complete(store.upsert([a], [basis(0)], provider))
        # Same chunk_id, new vector pointing along a different axis.
        a2 = chunk("schema_table_artist", "v2")
        loop.run_until_complete(store.upsert([a2], [basis(1)], provider))
        count = loop.run_until_complete(store.count())
        assert count == 1

        along_old = loop.run_until_complete(store.search(basis(0), top_k=5, provider=provider))
        along_new = loop.run_until_complete(store.search(basis(1), top_k=5, provider=provider))
        assert along_old == []                      # old direction no longer matches
        assert [r.chunk.chunk_id for r in along_new] == ["schema_table_artist"]
        assert along_new[0].chunk.content == "v2"    # payload replaced, id stable

    def test_deterministic_results(self, store):
        import asyncio

        provider = mini_provider()
        chunks = [chunk(f"schema_table_x{i}") for i in range(3)]
        vectors = [angled(0.7, 0.7) for _ in range(3)]  # identical direction â†’ ties
        loop = asyncio.new_event_loop()
        loop.run_until_complete(store.upsert(chunks, vectors, provider))
        first = loop.run_until_complete(store.search(basis(0), top_k=5, provider=provider))
        second = loop.run_until_complete(store.search(basis(0), top_k=5, provider=provider))
        assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]
        assert [r.chunk.chunk_id for r in first] == sorted(
            r.chunk.chunk_id for r in first
        )  # tie-break by ascending chunk_id

    def test_invalid_embedding_space_rejected(self, store):
        import asyncio

        loop = asyncio.new_event_loop()
        bge = bge_provider()
        a = chunk("schema_table_invoice")
        with pytest.raises(EmbeddingSpaceMismatchError):
            loop.run_until_complete(store.upsert([a], [basis(0)], bge))
        with pytest.raises(EmbeddingSpaceMismatchError):
            loop.run_until_complete(store.search("query", top_k=3, provider=bge))
        with pytest.raises(EmbeddingSpaceMismatchError):
            loop.run_until_complete(
                store.delete_by_space(EmbeddingSpace.BGE_SMALL_384)
            )

    def test_dimension_mismatch_rejected(self, store):
        import asyncio

        provider = mini_provider()
        bad = [0.0] * 8
        with pytest.raises(EmbeddingDimensionError):
            asyncio.run(
                store.upsert([chunk("c")], [bad], provider)
            )

    def test_blank_string_query_returns_empty(self, store):
        import asyncio

        provider = mini_provider()
        assert asyncio.run(
            store.search("   ", top_k=3, provider=provider)
        ) == []

    def test_string_query_requires_provider(self, store):
        import asyncio

        with pytest.raises(VectorStoreError):
            asyncio.run(
                store.search("q", top_k=3)
            )

    def test_delete_and_reindex(self, store):
        import asyncio

        provider = mini_provider()
        loop = asyncio.new_event_loop()
        a = chunk("schema_table_genre")
        loop.run_until_complete(store.upsert([a], [basis(0)], provider))
        removed = loop.run_until_complete(
            store.delete_by_space(EmbeddingSpace.MINILM_384)
        )
        assert removed == 1
        assert loop.run_until_complete(store.count()) == 0
        assert loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider)
        ) == []
        # Re-indexing after deletion works end to end.
        loop.run_until_complete(store.upsert([a], [basis(0)], provider))
        assert loop.run_until_complete(store.count()) == 1
        assert loop.run_until_complete(
            store.search(basis(0), top_k=5, provider=provider)
        )[0].chunk.chunk_id == "schema_table_genre"

    def test_count_scoped_to_other_space_returns_zero(self, store):
        import asyncio

        assert asyncio.run(
            store.count(EmbeddingSpace.BGE_SMALL_384)
        ) == 0

    def test_metadata_survives_roundtrip(self, store):
        import asyncio

        provider = mini_provider()
        rich = chunk(
            "sql_example_ex07",
            "Question: q\nSQL: SELECT 1;",
            doc_type=DocType.SQL_EXAMPLE,
            tables=["customer", "invoice"],
            columns=["invoice.total", "customer.customerid"],
            source="nl_to_sql_examples.json",
            metadata={"question": "q", "tags": ["join", "dates"]},
        )
        loop = asyncio.new_event_loop()
        loop.run_until_complete(store.upsert([rich], [basis(0)], provider))
        out = loop.run_until_complete(
            store.search(basis(0), top_k=1, provider=provider)
        )[0]
        assert out.chunk.metadata == rich.metadata
        assert out.chunk.tables == rich.tables
        assert out.chunk.columns == rich.columns
        assert out.chunk.source == rich.source
        assert out.chunk.doc_type is DocType.SQL_EXAMPLE


# â”€â”€ PostgreSQL store tests (mocked engines) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestPgVectorStoreUnit:
    @pytest.fixture()
    def provider(self) -> BGEProvider:
        return bge_provider()

    def test_implements_common_interface(self):
        assert issubclass(PgVectorStore, VectorStore)
        assert issubclass(FaissVectorStore, VectorStore)

    def test_upsert_parameterised_batch(self, provider):
        import asyncio

        store, admin_conn, _ = pg_store_mock(rowcount=2)
        chunks = [
            chunk("sql_example_ex01", "q1", doc_type=DocType.SQL_EXAMPLE,
                  tables=["invoice"], metadata={"question": "q1"}),
            chunk("business_glossary_revenue", "def", doc_type=DocType.GLOSSARY,
                  source="business_glossary.json"),
        ]
        written = asyncio.run(
            store.upsert(chunks, [basis(0), angled(0.6, 0.8)], provider)
        )
        assert written == 2

        assert len(admin_conn.executed) == 1
        sql, params = admin_conn.executed[0]
        assert "INSERT INTO rag_chunks" in sql
        assert 'ON CONFLICT ("chunk_id") DO UPDATE' in sql
        assert len(params) == 2                       # single batched executemany
        row = params[0]
        assert row["chunk_id"] == "sql_example_ex01"
        assert row["doc_type"] == "sql_example"
        assert row["embedding_space"] == "bge_small_384"
        assert row["embedding"].startswith("[") and row["embedding"].endswith("]")
        assert len(row["embedding"].split(",")) == DIM
        assert row["metadata"] == '{"question": "q1"}'
        assert row["tables"] == ["invoice"]

    def test_search_reads_via_reader_engine_and_orders_by_cosine(self, provider):
        import asyncio

        rows = [
            search_row("sql_example_ex01", 0.93),
            search_row("business_glossary_revenue", 0.51,
                       doc_type="business_glossary", tables=("invoice",)),
        ]
        store, admin_conn, reader_conn = pg_store_mock(fetchall_rows=rows)
        results = asyncio.run(
            store.search(basis(0), top_k=5, provider=provider)
        )
        # Reads must never touch the admin engine.
        assert admin_conn.executed == []
        sql, params = reader_conn.executed[0]
        assert "FROM rag_chunks" in sql
        assert 'WHERE "embedding_space" = :espace' in sql
        assert 'ORDER BY "embedding" <=> CAST(:qvec AS vector)' in sql
        assert "LIMIT :top_k" in sql
        assert params["espace"] == "bge_small_384"
        assert params["top_k"] == 5
        assert params["qvec"].startswith("[")

        assert [r.chunk.chunk_id for r in results] == [
            "sql_example_ex01", "business_glossary_revenue"
        ]
        assert [r.score for r in results] == [0.93, 0.51]
        assert [r.rank for r in results] == [1, 2]
        assert all(r.retriever == "pgvector" for r in results)
        assert all(r.strategy is None for r in results)
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert results[0].chunk.embedding_space is EmbeddingSpace.BGE_SMALL_384
        assert results[1].chunk.doc_type is DocType.GLOSSARY

    def test_metadata_filter_clauses_and_binds(self, provider):
        import asyncio

        rows = [search_row("sql_example_ex01", 0.8)]
        store, _, reader_conn = pg_store_mock(fetchall_rows=rows)
        asyncio.run(
            store.search(
                basis(0), top_k=3, provider=provider,
                doc_type=DocType.SQL_EXAMPLE,
                table_name="invoice",
                source="nl_to_sql_examples.json",
                metadata_filter={"question": "q1"},
            )
        )
        sql, params = reader_conn.executed[0]
        assert '"doc_type" = :doc_type_filter' in sql
        assert ':table_name = ANY("tables")' in sql
        assert '"source" = :source_filter' in sql
        assert '"metadata" @> CAST(:metadata_filter AS jsonb)' in sql
        assert params["doc_type_filter"] == "sql_example"
        assert params["table_name"] == "invoice"
        assert params["source_filter"] == "nl_to_sql_examples.json"
        assert '"question"' in params["metadata_filter"]

    def test_empty_search_results(self, provider):
        import asyncio

        store, _, reader_conn = pg_store_mock(fetchall_rows=[])
        results = asyncio.run(
            store.search(basis(0), top_k=5, provider=provider)
        )
        assert results == []
        assert len(reader_conn.executed) == 1

    def test_delete_by_space_uses_admin_engine(self, provider):
        import asyncio

        store, admin_conn, reader_conn = pg_store_mock(rowcount=7)
        removed = asyncio.run(
            store.delete_by_space(EmbeddingSpace.BGE_SMALL_384)
        )
        assert removed == 7
        assert reader_conn.executed == []          # deletes never read-role
        sql, params = admin_conn.executed[0]
        assert "DELETE FROM rag_chunks" in sql
        assert params == {"espace": "bge_small_384"}

    def test_count_reads_via_reader_engine(self, provider):
        import asyncio

        store, admin_conn, reader_conn = pg_store_mock(fetchone_row=(5,))
        n = asyncio.run(store.count())
        assert n == 5
        assert admin_conn.executed == []
        sql, params = reader_conn.executed[0]
        assert "COUNT(*)" in sql
        assert params == {"espace": "bge_small_384"}

    def test_reindex_sequence(self, provider):
        import asyncio

        store, admin_conn, _ = pg_store_mock(rowcount=1)
        loop = asyncio.new_event_loop()
        a = chunk("sql_example_ex01", "q")
        loop.run_until_complete(store.upsert([a], [basis(0)], provider))
        loop.run_until_complete(store.delete_by_space(EmbeddingSpace.BGE_SMALL_384))
        loop.run_until_complete(store.upsert([a], [basis(1)], provider))
        # Two write operations reached the admin engine in re-index order.
        assert len(admin_conn.executed) == 3  # upsert + delete + upsert

    def test_provider_space_mismatch_rejected(self):
        import asyncio

        store, _, _ = pg_store_mock()
        loop = asyncio.new_event_loop()
        mini = mini_provider()
        with pytest.raises(EmbeddingSpaceMismatchError):
            loop.run_until_complete(
                store.upsert([chunk("c")], [basis(0)], mini)
            )
        with pytest.raises(EmbeddingSpaceMismatchError):
            loop.run_until_complete(store.search("q", top_k=3, provider=mini))

    def test_chunk_space_tag_mismatch_rejected(self, provider):
        import asyncio

        store, _, _ = pg_store_mock()
        tagged = chunk("schema_table_invoice", embedding_space=EmbeddingSpace.MINILM_384)
        with pytest.raises(EmbeddingSpaceMismatchError):
            asyncio.run(
                store.upsert([tagged], [basis(0)], provider)
            )

    def test_vector_dimension_mismatch_rejected(self, provider):
        import asyncio

        store, _, _ = pg_store_mock()
        with pytest.raises(EmbeddingDimensionError):
            asyncio.run(
                store.upsert([chunk("c")], [[0.0] * 8], provider)
            )
        with pytest.raises(EmbeddingDimensionError):
            asyncio.run(store.search([0.0] * 8, top_k=3, provider=provider))

    def test_delete_wrong_space_rejected(self):
        import asyncio

        store, _, _ = pg_store_mock()
        with pytest.raises(EmbeddingSpaceMismatchError):
            asyncio.run(
                store.delete_by_space(EmbeddingSpace.MINILM_384)
            )

    def test_driver_errors_sanitised(self, provider):
        import asyncio

        class _Boom(_EngineMock):
            def begin(self):
                raise RuntimeError("FATAL: password is hunter2")

        admin = _Boom(_ConnMock(), use_begin=True)
        store = PgVectorStore(admin_engine=admin, reader_engine=_EngineMock(
            _ConnMock(), use_begin=False))
        with pytest.raises(VectorStoreError) as excinfo:
            asyncio.run(
                store.upsert([chunk("c")], [basis(0)], provider)
            )
        assert "hunter2" not in str(excinfo.value)
        assert "RuntimeError" in str(excinfo.value) or "upsert" in str(excinfo.value)

    def test_blank_string_query_returns_empty(self, provider):
        import asyncio

        store, _, reader_conn = pg_store_mock(fetchall_rows=[])
        assert asyncio.run(
            store.search("   ", top_k=3, provider=provider)
        ) == []
        assert reader_conn.executed == []


# â”€â”€ Cross-store contract â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestCommonAbstraction:
    def test_both_stores_are_vector_stores(self):
        assert isinstance(FaissVectorStore(), VectorStore)
        store, _, _ = pg_store_mock()
        assert isinstance(store, VectorStore)

    def test_both_return_compatible_retrieved_chunks(self):
        import asyncio

        provider_mini = mini_provider()
        provider_bge = bge_provider()
        faiss = FaissVectorStore()
        pg, _, _ = pg_store_mock(fetchall_rows=[search_row("sql_example_ex01", 0.9)])

        loop = asyncio.new_event_loop()
        loop.run_until_complete(
            faiss.upsert([chunk("schema_table_invoice")], [basis(0)], provider_mini)
        )
        f_hit = loop.run_until_complete(
            faiss.search(basis(0), top_k=1, provider=provider_mini)
        )[0]
        p_hit = loop.run_until_complete(
            pg.search(basis(0), top_k=1, provider=provider_bge)
        )[0]

        assert isinstance(f_hit, RetrievedChunk) and isinstance(p_hit, RetrievedChunk)
        assert {type(f_hit), type(p_hit)} == {RetrievedChunk}
        for hit in (f_hit, p_hit):
            assert hit.strategy is None
            assert isinstance(hit.chunk, DocumentChunk)
        assert f_hit.retriever == "faiss"
        assert p_hit.retriever == "pgvector"
