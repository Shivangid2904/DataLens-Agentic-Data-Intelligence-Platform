"""
backend/src/db/introspector.py
DataLens Stage 5 — Schema introspection with TTL cache

Queries information_schema on the admin engine to discover tables, columns,
primary keys, and foreign keys in the public schema.

The result is cached in memory behind an asyncio.Lock.  The cache expires
after SCHEMA_CACHE_TTL_SECONDS and is rebuilt on the next request.
invalidate_cache() forces a rebuild on the next call.

CTE aliases and subquery aliases are NOT present in information_schema; this
module returns only physical table names.  The SQL Validator (Wave 3) is
responsible for resolving CTE aliases from the AST before consulting the
schema.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)


# ── Pydantic models ────────────────────────────────────────────────────────────

class ColumnInfo(BaseModel):
    """Metadata for a single table column."""
    name: str
    data_type: str
    is_nullable: bool
    column_default: Optional[str] = None


class ForeignKey(BaseModel):
    """A single foreign-key relationship from this table to another."""
    column: str
    referenced_table: str
    referenced_column: str


class TableSchema(BaseModel):
    """Full structural metadata for one physical table."""
    table_name: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKey] = Field(default_factory=list)


class DatabaseSchema(BaseModel):
    """
    Full schema snapshot for the public schema of one database.

    introspected_at is a UTC ISO-8601 string; using str avoids
    JSON-serialisation issues with datetime across different Python versions.
    """
    database: str = "datalens"
    tables: list[TableSchema] = Field(default_factory=list)
    introspected_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def table_names(self) -> list[str]:
        """Return a sorted list of physical table names."""
        return sorted(t.table_name for t in self.tables)

    def to_prompt_string(self) -> str:
        """
        Format the schema as a compact, human-readable string suitable for
        injection into a Text-to-SQL prompt.

        Example output:
            Table: album
              Columns: albumid (integer, NOT NULL), title (character varying, NOT NULL)
              Primary Key: albumid
              Foreign Keys: artistid → artist.artistid
        """
        lines: list[str] = []
        for tbl in sorted(self.tables, key=lambda t: t.table_name):
            lines.append(f"Table: {tbl.table_name}")

            col_parts = []
            for col in tbl.columns:
                nullable = "NULL" if col.is_nullable else "NOT NULL"
                col_parts.append(f"{col.name} ({col.data_type}, {nullable})")
            lines.append(f"  Columns: {', '.join(col_parts)}")

            if tbl.primary_keys:
                lines.append(f"  Primary Key: {', '.join(tbl.primary_keys)}")

            for fk in tbl.foreign_keys:
                lines.append(
                    f"  Foreign Keys: {fk.column} → {fk.referenced_table}.{fk.referenced_column}"
                )

        return "\n".join(lines)


# ── Introspector ───────────────────────────────────────────────────────────────

_COLUMNS_SQL = text(
    """
    SELECT
        c.table_name,
        c.column_name,
        c.data_type,
        c.is_nullable,
        c.column_default
    FROM information_schema.columns c
    WHERE c.table_schema = 'public'
      AND c.table_catalog = current_database()
    ORDER BY c.table_name, c.ordinal_position
    """
)

_TABLES_SQL = text(
    """
    SELECT table_name
    FROM information_schema.tables
    WHERE table_schema = 'public'
      AND table_type   = 'BASE TABLE'
      AND table_catalog = current_database()
    ORDER BY table_name
    """
)

_PKS_SQL = text(
    """
    SELECT
        tc.table_name,
        kcu.column_name
    FROM information_schema.table_constraints  tc
    JOIN information_schema.key_column_usage   kcu
      ON tc.constraint_name = kcu.constraint_name
     AND tc.table_schema    = kcu.table_schema
    WHERE tc.constraint_type = 'PRIMARY KEY'
      AND tc.table_schema    = 'public'
      AND tc.table_catalog   = current_database()
    ORDER BY tc.table_name, kcu.ordinal_position
    """
)

_FKS_SQL = text(
    """
    SELECT
        kcu.table_name       AS src_table,
        kcu.column_name      AS src_col,
        ccu.table_name       AS tgt_table,
        ccu.column_name      AS tgt_col
    FROM information_schema.table_constraints  tc
    JOIN information_schema.key_column_usage   kcu
      ON tc.constraint_name = kcu.constraint_name
     AND tc.table_schema    = kcu.table_schema
    JOIN information_schema.constraint_column_usage ccu
      ON tc.constraint_name = ccu.constraint_name
     AND tc.table_schema    = ccu.table_schema
    WHERE tc.constraint_type = 'FOREIGN KEY'
      AND tc.table_schema    = 'public'
      AND tc.table_catalog   = current_database()
    ORDER BY kcu.table_name, kcu.column_name
    """
)


class SchemaIntrospector:
    """
    Introspects the public schema of the DataLens PostgreSQL database and
    caches the result for `ttl_seconds`.

    Thread-safety: an asyncio.Lock prevents concurrent re-introspection
    when the cache is stale.
    """

    def __init__(self, ttl_seconds: int = 300) -> None:
        self._ttl = ttl_seconds
        self._cache: Optional[DatabaseSchema] = None
        self._expires_at: float = 0.0
        self._lock: asyncio.Lock = asyncio.Lock()

    def invalidate_cache(self) -> None:
        """Force re-introspection on the next call to introspect()."""
        self._expires_at = 0.0

    async def introspect(self, engine: AsyncEngine) -> DatabaseSchema:
        """
        Return the cached DatabaseSchema, re-querying when stale.

        All four information_schema queries run inside a single read-only
        transaction on the admin engine.
        """
        async with self._lock:
            now = time.monotonic()
            if self._cache is not None and now < self._expires_at:
                return self._cache

            logger.debug("Schema cache miss — querying information_schema.")
            schema = await self._fetch(engine)
            self._cache = schema
            self._expires_at = now + self._ttl
            return schema

    async def _fetch(self, engine: AsyncEngine) -> DatabaseSchema:
        """Execute four information_schema queries in one transaction."""
        async with engine.connect() as conn:
            # Collect table names
            tbl_rows = (await conn.execute(_TABLES_SQL)).fetchall()
            table_names = [r[0] for r in tbl_rows]

            # Collect column metadata
            col_rows = (await conn.execute(_COLUMNS_SQL)).fetchall()

            # Collect primary keys
            pk_rows = (await conn.execute(_PKS_SQL)).fetchall()

            # Collect foreign keys
            fk_rows = (await conn.execute(_FKS_SQL)).fetchall()

        # Build lookup structures
        # columns: {table_name: [ColumnInfo, ...]}
        cols_by_table: dict[str, list[ColumnInfo]] = {t: [] for t in table_names}
        for r in col_rows:
            tname, cname, dtype, nullable_str, default = r
            if tname in cols_by_table:
                cols_by_table[tname].append(
                    ColumnInfo(
                        name=cname,
                        data_type=dtype,
                        is_nullable=(nullable_str.upper() == "YES"),
                        column_default=default,
                    )
                )

        # primary_keys: {table_name: [col, ...]}
        pks_by_table: dict[str, list[str]] = {t: [] for t in table_names}
        for r in pk_rows:
            tname, cname = r
            if tname in pks_by_table:
                pks_by_table[tname].append(cname)

        # foreign_keys: {table_name: [ForeignKey, ...]}
        fks_by_table: dict[str, list[ForeignKey]] = {t: [] for t in table_names}
        for r in fk_rows:
            src_tbl, src_col, tgt_tbl, tgt_col = r
            if src_tbl in fks_by_table:
                fks_by_table[src_tbl].append(
                    ForeignKey(
                        column=src_col,
                        referenced_table=tgt_tbl,
                        referenced_column=tgt_col,
                    )
                )

        tables = [
            TableSchema(
                table_name=t,
                columns=cols_by_table[t],
                primary_keys=pks_by_table[t],
                foreign_keys=fks_by_table[t],
            )
            for t in table_names
        ]

        logger.info(
            "Schema introspection complete: %d tables found.", len(tables)
        )
        return DatabaseSchema(tables=tables)
