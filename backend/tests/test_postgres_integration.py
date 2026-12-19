"""
backend/tests/test_postgres_integration.py
DataLens Stage 5 — Live PostgreSQL integration tests

All tests are marked @pytest.mark.postgres and require:
  • docker compose stack running (postgres service healthy)
  • POSTGRES_* and POSTGRES_READER_* env vars set (or DATABASE_* DSN vars)
  • Chinook data loaded (11 tables with correct row counts)

Run with:
  pytest -m postgres backend/tests/test_postgres_integration.py

Skip with:
  pytest -m "not postgres"
"""
from __future__ import annotations

import os
import pytest
import pytest_asyncio

from backend.src.db.config import PostgresConfig
from backend.src.db.engine import (
    dispose_engines,
    get_admin_engine,
    get_reader_engine,
    probe_admin_connection,
)
from backend.src.db.introspector import SchemaIntrospector

pytestmark = pytest.mark.postgres

CHINOOK_TABLES = {
    "artist", "album", "track", "genre", "mediatype",
    "playlist", "playlisttrack", "employee", "customer",
    "invoice", "invoiceline",
}

EXPECTED_COUNTS = {
    "artist": 275, "album": 347, "track": 3503, "genre": 25,
    "mediatype": 5, "playlist": 18, "playlisttrack": 8715,
    "employee": 8, "customer": 59, "invoice": 412, "invoiceline": 2240,
}


@pytest.fixture(scope="module")
def pg_cfg():
    """PostgresConfig built from env — skips the module when not configured."""
    # Use internal Docker hostname for container-to-container tests;
    # allow override via POSTGRES_HOST env var (defaults to 'postgres').
    cfg = PostgresConfig.from_env()
    if not cfg.enabled:
        pytest.skip("PostgreSQL not configured — set POSTGRES_* environment variables.")
    return cfg


@pytest.fixture(autouse=True, scope="module")
def cleanup_engines():
    yield
    import asyncio
    asyncio.run(dispose_engines())


# ── Connectivity ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_admin_connection(pg_cfg):
    result = await probe_admin_connection(pg_cfg)
    assert result["connected"] is True, f"Connection failed: {result['error']}"
    assert "PostgreSQL" in result["version"]


@pytest.mark.asyncio
async def test_admin_engine_query(pg_cfg):
    from sqlalchemy import text
    engine = get_admin_engine(pg_cfg)
    async with engine.connect() as conn:
        row = (await conn.execute(text("SELECT 1 AS n"))).fetchone()
    assert row[0] == 1


# ── Schema introspection ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_introspection_discovers_all_chinook_tables(pg_cfg):
    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)
    found = set(schema.table_names())
    missing = CHINOOK_TABLES - found
    assert not missing, f"Missing tables: {missing}"


@pytest.mark.asyncio
async def test_introspection_column_metadata(pg_cfg):
    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)
    artist = next(t for t in schema.tables if t.table_name == "artist")
    col_names = [c.name for c in artist.columns]
    assert "artistid" in col_names
    assert "name" in col_names


@pytest.mark.asyncio
async def test_introspection_primary_keys(pg_cfg):
    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)
    album = next(t for t in schema.tables if t.table_name == "album")
    assert "albumid" in album.primary_keys


@pytest.mark.asyncio
async def test_introspection_foreign_key_album_to_artist(pg_cfg):
    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)
    album = next(t for t in schema.tables if t.table_name == "album")
    fk_targets = [(fk.column, fk.referenced_table) for fk in album.foreign_keys]
    assert ("artistid", "artist") in fk_targets


@pytest.mark.asyncio
async def test_to_prompt_string_non_empty(pg_cfg):
    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)
    prompt = schema.to_prompt_string()
    assert len(prompt) > 100
    assert "Table: artist" in prompt


@pytest.mark.asyncio
async def test_introspection_cache_ttl(pg_cfg):
    """Second call within TTL returns the same object from cache."""
    introspector = SchemaIntrospector(ttl_seconds=300)
    engine = get_admin_engine(pg_cfg)
    schema1 = await introspector.introspect(engine)
    schema2 = await introspector.introspect(engine)
    assert schema1 is schema2


@pytest.mark.asyncio
async def test_introspection_invalidate_cache(pg_cfg):
    """After invalidation, a fresh schema is returned (different object)."""
    introspector = SchemaIntrospector(ttl_seconds=300)
    engine = get_admin_engine(pg_cfg)
    schema1 = await introspector.introspect(engine)
    introspector.invalidate_cache()
    schema2 = await introspector.introspect(engine)
    # Both should have same tables but be different objects
    assert schema1 is not schema2
    assert set(schema1.table_names()) == set(schema2.table_names())


# ── Chinook data ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_chinook_row_counts(pg_cfg):
    from sqlalchemy import text
    engine = get_admin_engine(pg_cfg)
    async with engine.connect() as conn:
        for table, expected in EXPECTED_COUNTS.items():
            row = (await conn.execute(text(f"SELECT COUNT(*) FROM {table}"))).fetchone()
            assert row[0] == expected, f"{table}: expected {expected}, got {row[0]}"


# ── Reader role permissions ────────────────────────────────────────────────────

@pytest.fixture
def reader_cfg(pg_cfg):
    if not pg_cfg.reader_dsn:
        pytest.skip("Reader DSN not configured — set POSTGRES_READER_PASSWORD.")
    return pg_cfg


@pytest.mark.asyncio
async def test_reader_can_select(reader_cfg):
    from sqlalchemy import text
    engine = get_reader_engine(reader_cfg)
    async with engine.connect() as conn:
        row = (await conn.execute(text("SELECT COUNT(*) FROM artist"))).fetchone()
    assert row[0] == 275


@pytest.mark.asyncio
async def test_reader_insert_denied(reader_cfg):
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError
    engine = get_reader_engine(reader_cfg)
    async with engine.connect() as conn:
        with pytest.raises(ProgrammingError):
            await conn.execute(text("INSERT INTO artist (name) VALUES ('__test__')"))


@pytest.mark.asyncio
async def test_reader_update_denied(reader_cfg):
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError
    engine = get_reader_engine(reader_cfg)
    async with engine.connect() as conn:
        with pytest.raises(ProgrammingError):
            await conn.execute(text("UPDATE artist SET name = '__test__' WHERE artistid = 1"))


@pytest.mark.asyncio
async def test_reader_delete_denied(reader_cfg):
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError
    engine = get_reader_engine(reader_cfg)
    async with engine.connect() as conn:
        with pytest.raises(ProgrammingError):
            await conn.execute(text("DELETE FROM artist WHERE artistid = 1"))


@pytest.mark.asyncio
async def test_reader_create_and_truncate_denied(reader_cfg):
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError
    engine = get_reader_engine(reader_cfg)
    async with engine.connect() as conn:
        with pytest.raises(ProgrammingError):
            await conn.execute(text("CREATE TABLE __evil (id INT)"))
    async with engine.connect() as conn:
        with pytest.raises(ProgrammingError):
            await conn.execute(text("TRUNCATE TABLE artist"))


# ── Wave 3: Safe SQL Validator & Executor live tests ──────────────────────────


@pytest.mark.asyncio
async def test_wave3_successful_analytical_queries(reader_cfg):
    from backend.src.db.sql_executor import execute_query
    from backend.src.db.sql_validator import SQLValidator

    validator = SQLValidator(known_tables=CHINOOK_TABLES, max_rows=reader_cfg.max_result_rows)

    # 1. Simple SELECT against artist
    r1 = await execute_query(
        "SELECT artistid, name FROM artist ORDER BY artistid LIMIT 5",
        cfg=reader_cfg,
        validator=validator,
    )
    assert r1.row_count == 5
    assert r1.truncated is False

    # 2. Aggregation against track
    r2 = await execute_query(
        "SELECT COUNT(*) AS total_tracks, ROUND(AVG(unitprice), 2) AS avg_price FROM track",
        cfg=reader_cfg,
        validator=validator,
    )
    assert r2.rows[0][0] == 3503

    # 3. JOIN between artist and album
    r3 = await execute_query(
        "SELECT ar.name, COUNT(al.albumid) AS albums "
        "FROM artist ar JOIN album al ON ar.artistid = al.artistid "
        "GROUP BY ar.name ORDER BY albums DESC LIMIT 3",
        cfg=reader_cfg,
        validator=validator,
    )
    assert r3.row_count == 3

    # 4. CTE query against Chinook tables
    r4 = await execute_query(
        "WITH rock_tracks AS (SELECT trackid FROM track WHERE genreid = 1) "
        "SELECT COUNT(*) AS cnt FROM rock_tracks",
        cfg=reader_cfg,
        validator=validator,
    )
    assert r4.rows[0][0] > 0

    # 5. Multi-FK relationship query
    r5 = await execute_query(
        "SELECT c.country, SUM(il.unitprice * il.quantity) AS revenue "
        "FROM customer c "
        "JOIN invoice i ON c.customerid = i.customerid "
        "JOIN invoiceline il ON i.invoiceid = il.invoiceid "
        "JOIN track t ON il.trackid = t.trackid "
        "GROUP BY c.country ORDER BY revenue DESC LIMIT 5",
        cfg=reader_cfg,
        validator=validator,
    )
    assert r5.row_count == 5


@pytest.mark.asyncio
async def test_wave3_validator_rejections_and_limit_clamping(reader_cfg):
    from dataclasses import replace
    from backend.src.db.sql_executor import execute_query
    from backend.src.db.sql_validator import (
        DestructiveStatementError,
        SQLValidator,
        SystemSchemaAccessError,
    )

    validator = SQLValidator(known_tables=CHINOOK_TABLES, max_rows=50)
    small_cfg = replace(reader_cfg, max_result_rows=50)

    with pytest.raises(DestructiveStatementError):
        await execute_query("DELETE FROM artist WHERE artistid = 1", cfg=small_cfg, validator=validator)

    with pytest.raises(SystemSchemaAccessError):
        await execute_query("SELECT * FROM pg_catalog.pg_tables", cfg=small_cfg, validator=validator)

    # Oversized LIMIT clamped to 50 on track (3503 rows)
    res = await execute_query(
        "SELECT trackid, name FROM track LIMIT 5000",
        cfg=small_cfg,
        validator=validator,
    )
    assert res.row_count == 50
    assert res.truncated is True


@pytest.mark.asyncio
async def test_wave3_statement_timeout_and_pool_recovery(reader_cfg):
    from dataclasses import replace
    from backend.src.db.sql_executor import QueryTimeoutError, execute_query
    from backend.src.db.sql_validator import SQLValidator

    timeout_cfg = replace(reader_cfg, query_timeout_seconds=1, max_result_rows=10)
    validator = SQLValidator(known_tables=CHINOOK_TABLES, max_rows=10)

    # Heavy multi-way Cartesian join without pg_sleep (pg_sleep is blocked by SQLValidator)
    heavy_sql = (
        "SELECT COUNT(*) FROM track t1 "
        "CROSS JOIN track t2 "
        "CROSS JOIN invoiceline il "
        "WHERE t1.name || t2.name || il.invoicelineid::text LIKE '%zzzz_never_match%'"
    )
    with pytest.raises(QueryTimeoutError):
        await execute_query(heavy_sql, cfg=timeout_cfg, validator=validator)

    # Pool/session must remain healthy after timeout
    recovery = await execute_query(
        "SELECT COUNT(*) FROM artist", cfg=reader_cfg, validator=validator
    )
    assert recovery.rows[0][0] == 275


# ── Stage 7 Wave 1: Question Understanding with live Chinook schema ──────────


@pytest.mark.asyncio
async def test_wave1_question_understanding_with_live_introspector(pg_cfg):
    from backend.src.agents.text_to_sql import (
        SchemaAwareQuestionAnalyzer,
        SchemaSupportStatus,
    )

    introspector = SchemaIntrospector(ttl_seconds=60)
    engine = get_admin_engine(pg_cfg)
    schema = await introspector.introspect(engine)

    analyzer = SchemaAwareQuestionAnalyzer(schema)
    res = await analyzer.analyze("Which artists have the most tracks?")
    assert res.support_status == SchemaSupportStatus.SUPPORTED
    table_names = {t.table_name for t in res.relevant_tables}
    assert {"artist", "album", "track"}.issubset(table_names)
    assert res.required_operations.aggregation is True
    assert res.required_operations.group_by is True

    amb = await analyzer.analyze("Show me the best customers.")
    assert amb.is_ambiguous is True
    assert amb.support_status == SchemaSupportStatus.AMBIGUOUS
