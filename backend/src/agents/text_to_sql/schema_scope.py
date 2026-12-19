"""
backend/src/agents/text_to_sql/schema_scope.py
DataLens Stage 7, Wave 6 — Text-to-SQL business-schema scope.

Stage 6 RAG infrastructure tables (e.g. `rag_chunks`) live in the same
PostgreSQL schema as the business data. Introspection returns them, but they
must never enter the Text-to-SQL catalog: the question analyzer, schema
context builder, and SQL validator would otherwise treat them as answerable
tables.

`scope_database_schema` applies an explicit, configurable exclusion list
(env: SQL_EXCLUDED_TABLES, default `rag_*`) once, at pipeline composition
time. Every downstream consumer receives the already-scoped DatabaseSchema,
so analyzer, context builder, and validator stay consistent. Introspection
itself is untouched — other consumers (generic /api/db/query, RAG stores)
still see the full schema.
"""

from __future__ import annotations

import fnmatch
from typing import Iterable, Optional, Tuple

from backend.src.db.introspector import DatabaseSchema

# Stage 6 infrastructure prefixes excluded from the Text-to-SQL scope by
# default. Configurable via SQL_EXCLUDED_TABLES.
DEFAULT_EXCLUDED_TABLE_PATTERNS: Tuple[str, ...] = ("rag_*",)


def is_excluded_table(table_name: str, patterns: Iterable[str]) -> bool:
    """Return True when `table_name` matches any exclusion pattern.

    Patterns are case-insensitive; `*` matches any suffix (fnmatch glob).
    """
    name = table_name.lower()
    return any(fnmatch.fnmatchcase(name, p.strip().lower()) for p in patterns if p.strip())


def scope_database_schema(
    schema: DatabaseSchema,
    patterns: Optional[Iterable[str]] = None,
) -> DatabaseSchema:
    """
    Return a copy of `schema` with excluded tables removed.

    Foreign keys referencing excluded tables are dropped as well, so join
    discovery cannot route through infrastructure tables. `patterns=None`
    falls back to DEFAULT_EXCLUDED_TABLE_PATTERNS; an empty iterable disables
    scoping entirely.
    """
    effective = (
        DEFAULT_EXCLUDED_TABLE_PATTERNS if patterns is None else tuple(patterns)
    )
    if not effective:
        return schema

    kept_names = {t.table_name.lower() for t in schema.tables}
    kept_names -= {
        t.table_name.lower()
        for t in schema.tables
        if is_excluded_table(t.table_name, effective)
    }
    kept = []
    for table in schema.tables:
        if is_excluded_table(table.table_name, effective):
            continue
        kept.append(
            table.model_copy(
                update={
                    "foreign_keys": [
                        fk
                        for fk in table.foreign_keys
                        if fk.referenced_table.lower() in kept_names
                    ]
                }
            )
        )
    return schema.model_copy(update={"tables": kept})


__all__ = [
    "DEFAULT_EXCLUDED_TABLE_PATTERNS",
    "is_excluded_table",
    "scope_database_schema",
]
