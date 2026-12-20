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
    context_names = (
        {t.lower() for t in understanding.context_tables}
        if understanding.context_tables
        else None
    )
    prompt_understanding = (
        understanding
        if context_names is None
        else understanding.model_copy(
            update={
                "relevant_tables": [
                    rt
                    for rt in understanding.relevant_tables
                    if rt.table_name.lower() in context_names
                ]
            }
        )
    )
    columns_by_table = _columns_for_context(prompt_understanding, schema)

    if not prompt_understanding.relevant_tables:
        lines.append("- (none)")
    for table in prompt_understanding.relevant_tables:
        role = "bridge" if table.is_bridge_table else "matched"
        lines.append(f"- {table.table_name} [{role}]")
        for column_line in columns_by_table.get(table.table_name.lower(), []):
            lines.append(f"    {column_line}")

    foreign_keys = _foreign_key_lines(understanding, schema)
    lines.append("Foreign keys:")
    if not foreign_keys:
        lines.append("- (none)")
    lines.extend(foreign_keys)

    if understanding.join_paths:
        lines.append("Join paths:")
        for path in understanding.join_paths:
            joined = " -> ".join(path.tables)
            lines.append(f"- {joined}: {path.description}")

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
        f"limit={limit}"
    )
    return "\n".join(lines)


def _columns_for_context(
    understanding: QuestionUnderstandingResult,
    schema: Optional[DatabaseSchema],
) -> dict[str, list[str]]:
    if schema is None:
        columns_by_table: dict[str, list[str]] = {}
        for column in understanding.relevant_columns:
            columns_by_table.setdefault(column.table_name.lower(), []).append(
                _format_column(column)
            )
        return columns_by_table

    catalog = {table.table_name.lower(): table for table in schema.tables}
    columns_by_table = {}
    for relevant in understanding.relevant_tables:
        table = catalog.get(relevant.table_name.lower())
        if table is None:
            columns_by_table[relevant.table_name.lower()] = [
                _format_column(column)
                for column in understanding.relevant_columns
                if column.table_name.lower() == relevant.table_name.lower()
            ]
            continue
        primary_keys = {key.lower() for key in table.primary_keys}
        rendered: list[str] = []
        for column in table.columns:
            flags = ["primary key"] if column.name.lower() in primary_keys else []
            dtype = column.data_type.strip() if column.data_type else "unknown"
            suffix = f" ({', '.join(flags)})" if flags else ""
            rendered.append(f"{column.name} {dtype}{suffix}")
        columns_by_table[relevant.table_name.lower()] = rendered
    return columns_by_table


def _foreign_key_lines(
    understanding: QuestionUnderstandingResult,
    schema: Optional[DatabaseSchema],
) -> list[str]:
    relevant = {table.table_name.lower() for table in understanding.relevant_tables}
    seen: set[tuple[str, str, str, str]] = set()
    lines: list[str] = []

    def add(from_table: str, from_column: str, to_table: str, to_column: str) -> None:
        key = (from_table.lower(), from_column.lower(), to_table.lower(), to_column.lower())
        if key in seen:
            return
        if relevant and (key[0] not in relevant or key[2] not in relevant):
            return
        seen.add(key)
        lines.append(f"- {from_table}.{from_column} -> {to_table}.{to_column}")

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
    return lines


def _format_column(column: RelevantColumn) -> str:
    flags: list[str] = []
    if column.is_primary_key:
        flags.append("primary key")
    dtype = column.data_type.strip() if column.data_type else "unknown"
    suffix = f" ({', '.join(flags)})" if flags else ""
    return f"{column.column_name} {dtype}{suffix}"
