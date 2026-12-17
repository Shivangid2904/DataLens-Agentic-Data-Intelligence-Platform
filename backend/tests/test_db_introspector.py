"""
backend/tests/test_db_introspector.py

Unit tests for SchemaIntrospector, DatabaseSchema, and Pydantic models.
No live database — all engine interaction is mocked.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    SchemaIntrospector,
    TableSchema,
)


# ── Pydantic model tests ───────────────────────────────────────────────────────

class TestColumnInfo:
    def test_nullable_true(self):
        c = ColumnInfo(name="col", data_type="integer", is_nullable=True)
        assert c.is_nullable is True
        assert c.column_default is None

    def test_not_nullable_with_default(self):
        c = ColumnInfo(name="id", data_type="integer", is_nullable=False, column_default="nextval('seq')")
        assert c.is_nullable is False
        assert "nextval" in c.column_default


class TestForeignKey:
    def test_fields(self):
        fk = ForeignKey(column="artistid", referenced_table="artist", referenced_column="artistid")
        assert fk.referenced_table == "artist"


class TestTableSchema:
    def test_empty_pks_and_fks(self):
        t = TableSchema(table_name="test")
        assert t.primary_keys == []
        assert t.foreign_keys == []


class TestDatabaseSchema:
    def _make_schema(self):
        return DatabaseSchema(
            tables=[
                TableSchema(
                    table_name="album",
                    columns=[
                        ColumnInfo(name="albumid", data_type="integer", is_nullable=False),
                        ColumnInfo(name="title", data_type="character varying", is_nullable=False),
                        ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                    ],
                    primary_keys=["albumid"],
                    foreign_keys=[ForeignKey(column="artistid", referenced_table="artist", referenced_column="artistid")],
                ),
                TableSchema(
                    table_name="artist",
                    columns=[
                        ColumnInfo(name="artistid", data_type="integer", is_nullable=False),
                        ColumnInfo(name="name", data_type="character varying", is_nullable=True),
                    ],
                    primary_keys=["artistid"],
                    foreign_keys=[],
                ),
            ]
        )

    def test_table_names_sorted(self):
        schema = self._make_schema()
        assert schema.table_names() == ["album", "artist"]

    def test_to_prompt_string_contains_all_tables(self):
        schema = self._make_schema()
        prompt = schema.to_prompt_string()
        assert "Table: album" in prompt
        assert "Table: artist" in prompt

    def test_to_prompt_string_contains_columns(self):
        schema = self._make_schema()
        prompt = schema.to_prompt_string()
        assert "albumid" in prompt
        assert "character varying" in prompt

    def test_to_prompt_string_contains_pk(self):
        schema = self._make_schema()
        prompt = schema.to_prompt_string()
        assert "Primary Key: albumid" in prompt

    def test_to_prompt_string_contains_fk(self):
        schema = self._make_schema()
        prompt = schema.to_prompt_string()
        assert "artistid → artist.artistid" in prompt

    def test_to_prompt_string_nullable_shown(self):
        schema = self._make_schema()
        prompt = schema.to_prompt_string()
        assert "NOT NULL" in prompt
        assert "NULL" in prompt

    def test_introspected_at_set(self):
        schema = self._make_schema()
        assert schema.introspected_at  # non-empty string
        assert "T" in schema.introspected_at  # ISO format contains T

    def test_serialises_to_dict(self):
        schema = self._make_schema()
        d = schema.model_dump()
        assert "tables" in d
        assert len(d["tables"]) == 2


# ── SchemaIntrospector unit tests (mocked engine) ─────────────────────────────

def _make_mock_engine(table_rows, col_rows, pk_rows, fk_rows):
    """
    Build a mock AsyncEngine whose connect() returns a mock connection
    that returns canned rows for each of the four SQL queries in order.
    """
    mock_conn = AsyncMock()
    # execute() calls return values in sequence: tables, cols, pks, fks
    execute_results = []
    for rows in [table_rows, col_rows, pk_rows, fk_rows]:
        result = MagicMock()
        result.fetchall.return_value = rows
        execute_results.append(result)

    mock_conn.execute = AsyncMock(side_effect=execute_results)
    mock_conn.__aenter__ = AsyncMock(return_value=mock_conn)
    mock_conn.__aexit__ = AsyncMock(return_value=False)

    mock_engine = MagicMock()
    mock_engine.connect = MagicMock(return_value=mock_conn)
    return mock_engine


SAMPLE_TABLE_ROWS  = [("artist",), ("album",)]
SAMPLE_COL_ROWS    = [
    ("artist", "artistid", "integer",          "NO", None),
    ("artist", "name",     "character varying", "YES", None),
    ("album",  "albumid",  "integer",           "NO", None),
    ("album",  "title",    "character varying", "NO", None),
    ("album",  "artistid", "integer",           "NO", None),
]
SAMPLE_PK_ROWS     = [("artist", "artistid"), ("album", "albumid")]
SAMPLE_FK_ROWS     = [("album", "artistid", "artist", "artistid")]


@pytest.mark.asyncio
async def test_introspect_returns_correct_tables():
    engine = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector(ttl_seconds=300)
    schema = await introspector.introspect(engine)
    assert set(schema.table_names()) == {"artist", "album"}


@pytest.mark.asyncio
async def test_introspect_columns_mapped():
    engine = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector()
    schema = await introspector.introspect(engine)
    artist = next(t for t in schema.tables if t.table_name == "artist")
    assert len(artist.columns) == 2
    assert artist.columns[0].name == "artistid"
    assert artist.columns[0].is_nullable is False
    assert artist.columns[1].name == "name"
    assert artist.columns[1].is_nullable is True


@pytest.mark.asyncio
async def test_introspect_primary_keys():
    engine = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector()
    schema = await introspector.introspect(engine)
    album = next(t for t in schema.tables if t.table_name == "album")
    assert album.primary_keys == ["albumid"]


@pytest.mark.asyncio
async def test_introspect_foreign_keys():
    engine = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector()
    schema = await introspector.introspect(engine)
    album = next(t for t in schema.tables if t.table_name == "album")
    assert len(album.foreign_keys) == 1
    fk = album.foreign_keys[0]
    assert fk.column == "artistid"
    assert fk.referenced_table == "artist"
    assert fk.referenced_column == "artistid"


@pytest.mark.asyncio
async def test_introspect_table_no_pks():
    # Table with no PKs → empty list (not an error)
    engine = _make_mock_engine(
        [("nopk",)],
        [("nopk", "col", "text", "YES", None)],
        [],   # no PK rows
        [],
    )
    introspector = SchemaIntrospector()
    schema = await introspector.introspect(engine)
    nopk = schema.tables[0]
    assert nopk.primary_keys == []


@pytest.mark.asyncio
async def test_cache_hit_does_not_requery():
    engine = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector(ttl_seconds=300)

    result1 = await introspector.introspect(engine)
    # Reset engine mock — a second call to introspect should NOT call execute again
    engine2 = _make_mock_engine([], [], [], [])
    result2 = await introspector.introspect(engine2)   # should use cache, ignore engine2

    assert result1 is result2  # same object returned from cache


@pytest.mark.asyncio
async def test_cache_miss_after_invalidate():
    engine1 = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector(ttl_seconds=300)
    await introspector.introspect(engine1)

    introspector.invalidate_cache()

    engine2 = _make_mock_engine([("genre",)], [("genre", "genreid", "integer", "NO", None)], [("genre", "genreid")], [])
    result2 = await introspector.introspect(engine2)
    # Should have re-queried engine2, not returned the old cache
    assert result2.table_names() == ["genre"]


@pytest.mark.asyncio
async def test_cache_expires_after_ttl(monkeypatch):
    engine1 = _make_mock_engine(SAMPLE_TABLE_ROWS, SAMPLE_COL_ROWS, SAMPLE_PK_ROWS, SAMPLE_FK_ROWS)
    introspector = SchemaIntrospector(ttl_seconds=1)
    await introspector.introspect(engine1)

    # Advance the monotonic clock past TTL
    original_time = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: original_time() + 10)

    engine2 = _make_mock_engine([("genre",)], [("genre", "genreid", "integer", "NO", None)], [("genre", "genreid")], [])
    result2 = await introspector.introspect(engine2)
    assert result2.table_names() == ["genre"]
