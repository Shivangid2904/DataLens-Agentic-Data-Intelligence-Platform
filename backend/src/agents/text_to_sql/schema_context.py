"""
backend/src/agents/text_to_sql/schema_context.py
DataLens Stage 7, Wave 2 — Focused schema context for SQL generation.

Built only from a Wave 1 `QuestionUnderstandingResult`. The full database
catalog is never serialized into the prompt.
"""

from __future__ import annotations

from typing import Optional

from backend.src.agents.text_to_sql.schemas import QuestionUnderstandingResult, RelevantColumn
from backend.src.db.introspector import DatabaseSchema


def build_schema_context(
    understanding: QuestionUnderstandingResult,
    schema: Optional[DatabaseSchema] = None,
) -> str:
    """
    Render the tables, columns, and foreign keys Wave 1 selected.

    When a `DatabaseSchema` is supplied, every column of those tables is
    included so join keys are visible. Tables outside the Wave 1 result are
    omitted.
    """
    lines: list[str] = ["Relevant tables:"]
    # Stage 14: the analyzer may scope the prompt to a high-confidence
    # subset (context_tables). Tables outside that subset stay in
    # relevant_tables for validation/join purposes but their column lists
    # are withheld from the prompt so the model cannot hallucinate
    # unrelated metrics from them.
    # Stage 17.3: withheld tables that participate in a declared foreign
    # key still expose their join-key columns (marked "[join keys only]")
    # so valid JOIN ... ON conditions remain expressible; every other
    # column stays hidden.
    context_names = (
        {t.lower() for t in understanding.context_tables}
        if understanding.context_tables
        else None
    )
    foreign_keys = _declared_foreign_keys(understanding, schema)
    join_key_columns = _join_key_columns(foreign_keys)
    withheld = (
        {
            table.table_name.lower()
            for table in understanding.relevant_tables
        }
        - context_names
        if context_names is not None
        else set()
    )
    # Every withheld table is restricted to its declared join-key columns;
    # tables with no FK participation render no columns and are omitted.
    columns_by_table = _columns_for_context(
        understanding,
        schema,
        join_key_only=withheld,
        join_key_columns=join_key_columns,
    )

    if not understanding.relevant_tables:
        lines.append("- (none)")
    for table in understanding.relevant_tables:
        table_name = table.table_name.lower()
        in_context = context_names is None or table_name in context_names
        column_lines = columns_by_table.get(table_name, [])
        if not in_context:
            if not column_lines:
                continue
            lines.append(f"- {table.table_name} [join keys only]")
        else:
            role = "bridge" if table.is_bridge_table else "matched"
            lines.append(f"- {table.table_name} [{role}]")
        for column_line in column_lines:
            lines.append(f"    {column_line}")

    lines.append("Foreign keys:")
    if not foreign_keys:
        lines.append("- (none)")
    else:
        lines.extend(
            f"- {from_table}.{from_column} -> {to_table}.{to_column}"
            for from_table, from_column, to_table, to_column in foreign_keys
        )

    if understanding.join_paths:
        lines.append("Join paths:")
        for path in understanding.join_paths:
            joined = " -> ".join(path.tables)
            hops = "; ".join(
                f"{edge.from_table}.{edge.from_column} = "
                f"{edge.to_table}.{edge.to_column}"
                for edge in path.edges
            )
            suffix = f" ({hops})" if hops else ""
            lines.append(f"- {joined}: {path.description}{suffix}")

    # Analyzer-selected columns are the disambiguation signal for measures
    # that exist on several tables (e.g. track.unitprice vs
    # invoiceline.unitprice, missions.is_success vs organization_mri.
    # success_rate). They are hints, not an exhaustive whitelist.
    if understanding.relevant_columns:
        lines.append("Analyzer-selected columns:")
        for column in understanding.relevant_columns:
            lines.append(
                f"- {column.table_name}.{column.column_name}"
                f" ({column.reason})"
            )

    ops = understanding.required_operations
    functions = ", ".join(ops.aggregation_functions) if ops.aggregation_functions else "none"
    limit = str(ops.limit) if ops.limit is not None else "none"
    lines.append(
        "Requested shape: "
        f"where={str(ops.where).lower()}, "
        f"aggregation={str(ops.aggregation).lower()}, "
        f"functions={functions}, "
        f"group_by={str(ops.group_by).lower()}, "
        f"order_by={str(ops.order_by).lower()}, "
        f"limit={limit}, "
        f"distinct={str(ops.distinct).lower()}"
    )
    return "\n".join(lines)


def _columns_for_context(
    understanding: QuestionUnderstandingResult,
    schema: Optional[DatabaseSchema],
    *,
    join_key_only: Optional[set[str]] = None,
    join_key_columns: Optional[dict[str, set[str]]] = None,
) -> dict[str, list[str]]:
    join_key_only = join_key_only or set()
    join_key_columns = join_key_columns or {}

    def _visible(column_name: str, table_name: str) -> bool:
        table_key = table_name.lower()
        if table_key not in join_key_only:
            return True
        return column_name.lower() in join_key_columns.get(table_key, set())

    if schema is None:
        columns_by_table: dict[str, list[str]] = {}
        for column in understanding.relevant_columns:
            if not _visible(column.column_name, column.table_name):
                continue
            columns_by_table.setdefault(column.table_name.lower(), []).append(
                _format_column(column)
            )
        return columns_by_table

    catalog = {table.table_name.lower(): table for table in schema.tables}
    columns_by_table = {}
    for relevant in understanding.relevant_tables:
        table_key = relevant.table_name.lower()
        table = catalog.get(table_key)
        if table is None:
            columns_by_table[table_key] = [
                _format_column(column)
                for column in understanding.relevant_columns
                if column.table_name.lower() == table_key
                and _visible(column.column_name, column.table_name)
            ]
            continue
        primary_keys = {key.lower() for key in table.primary_keys}
        rendered: list[str] = []
        for column in table.columns:
            if not _visible(column.name, table_key):
                continue
            flags = ["primary key"] if column.name.lower() in primary_keys else []
            dtype = column.data_type.strip() if column.data_type else "unknown"
            suffix = f" ({', '.join(flags)})" if flags else ""
            rendered.append(f"{column.name} {dtype}{suffix}")
        columns_by_table[table_key] = rendered
    return columns_by_table


def _declared_foreign_keys(
    understanding: QuestionUnderstandingResult,
    schema: Optional[DatabaseSchema],
) -> list[tuple[str, str, str, str]]:
    """
    Declared foreign-key edges among the question's relevant tables, as
    ``(from_table, from_column, to_table, to_column)`` tuples. This is the
    single source for both the prompt's Foreign keys section and the
    join-key column visibility computed for withheld tables.
    """
    relevant = {table.table_name.lower() for table in understanding.relevant_tables}
    seen: set[tuple[str, str, str, str]] = set()
    keys: list[tuple[str, str, str, str]] = []

    def add(from_table: str, from_column: str, to_table: str, to_column: str) -> None:
        key = (
            from_table.lower(),
            from_column.lower(),
            to_table.lower(),
            to_column.lower(),
        )
        if key in seen:
            return
        if relevant and (key[0] not in relevant or key[2] not in relevant):
            return
        seen.add(key)
        keys.append((from_table, from_column, to_table, to_column))

    for edge in understanding.relationships:
        add(edge.from_table, edge.from_column, edge.to_table, edge.to_column)
    if schema is not None:
        for table in schema.tables:
            for foreign_key in table.foreign_keys:
                add(
                    table.table_name,
                    foreign_key.column,
                    foreign_key.referenced_table,
                    foreign_key.referenced_column,
                )
    return keys


def _join_key_columns(
    foreign_keys: list[tuple[str, str, str, str]],
) -> dict[str, set[str]]:
    """Map each table to the lowercase column names used by declared FKs."""
    result: dict[str, set[str]] = {}
    for from_table, from_column, to_table, to_column in foreign_keys:
        result.setdefault(from_table.lower(), set()).add(from_column.lower())
        result.setdefault(to_table.lower(), set()).add(to_column.lower())
    return result


def _format_column(column: RelevantColumn) -> str:
    flags: list[str] = []
    if column.is_primary_key:
        flags.append("primary key")
    dtype = column.data_type.strip() if column.data_type else "unknown"
    suffix = f" ({', '.join(flags)})" if flags else ""
    return f"{column.column_name} {dtype}{suffix}"
