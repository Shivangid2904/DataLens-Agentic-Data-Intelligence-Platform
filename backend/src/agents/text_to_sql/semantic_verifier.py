"""
backend/src/agents/text_to_sql/semantic_verifier.py
DataLens Stage 7, Wave 7 — Lightweight semantic SQL verification.

Runs AFTER the Stage 5 SQLValidator has accepted a query and BEFORE the
generator declares success. It compares the sqlglot AST against the Wave 1
understanding result and the introspected FK graph to surface *semantic*
problems the structural validator cannot see:

  ERROR (definite, correctable):
    - disconnected_join_graph: query tables are not connected by FK edges.
    - grain_multiplying_join: an INNER JOIN to a non-contributing child/detail
      table that is not mentioned in the question and is not a required
      bridge can silently multiply COUNT/SUM aggregates.

  WARNING (advisory only, never blocks success):
    - non_contributing_join: a joined table contributes no columns outside
      its join condition.
    - aggregate_table_outside_analysis: an aggregate reads a column from a
      table absent from the analyzer's relevant set.

The verifier never executes SQL, never replaces SQLValidator, and only
reports diagnostics — the caller decides whether to feed them back into the
existing bounded correction loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp

from backend.src.agents.text_to_sql.question_understanding import (
    _STOPWORDS,
    _compound_token_forms,
    _split_identifier,
    _tokenize_question,
)
from backend.src.agents.text_to_sql.schemas import QuestionUnderstandingResult
from backend.src.db.introspector import DatabaseSchema


@dataclass
class SemanticDiagnostic:
    """One semantic observation about generated SQL."""

    severity: str  # "error" | "warning"
    code: str
    message: str
    tables: List[str] = field(default_factory=list)


# Aggregate expressions whose result changes when a join multiplies rows.
_GRAIN_SENSITIVE_AGGREGATES = (exp.Count, exp.Sum)


def _question_content_tokens(question: str) -> Set[str]:
    return {t for t in _tokenize_question(question) if t not in _STOPWORDS}


def _question_compound_tokens(question: str) -> Set[str]:
    """Concatenated multi-word forms so 'invoice line' matches 'invoiceline'."""
    tokens = [t for t in _tokenize_question(question) if t not in _STOPWORDS]
    return _compound_token_forms(tokens)


def _identifier_tokens(table_name: str) -> Set[str]:
    return {t for t in _split_identifier(table_name) if t and t != "id"}


def _query_tables(ast: exp.Expression) -> List[str]:
    names = []
    for table in ast.find_all(exp.Table):
        name = (table.name or "").lower()
        if name and name not in names:
            names.append(name)
    return names


def _alias_map(ast: exp.Expression) -> Dict[str, str]:
    """Map column qualifier (alias or table name) -> real table name."""
    mapping: Dict[str, str] = {}
    for table in ast.find_all(exp.Table):
        real = (table.name or "").lower()
        if not real:
            continue
        mapping[real] = real
        alias = (table.alias or "").lower()
        if alias:
            mapping[alias] = real
    return mapping


def _contributing_tables(ast: exp.Expression, alias_map: Dict[str, str]) -> Set[str]:
    """
    Tables referenced by columns OUTSIDE join ON-conditions. Columns inside
    exp.Join conditions are join keys, not analytical contribution.
    """
    # SELECT output aliases (e.g. ORDER BY track_count) parse as unqualified
    # columns; they must not count as table references.
    output_aliases = {
        (a.alias or "").lower() for a in ast.find_all(exp.Alias) if a.alias
    }
    contributing: Set[str] = set()
    has_unqualified = False
    for column in ast.find_all(exp.Column):
        if column.find_ancestor(exp.Join) is not None:
            continue
        qualifier = (column.table or "").lower()
        if not qualifier:
            if (column.name or "").lower() not in output_aliases:
                has_unqualified = True
            continue
        real = alias_map.get(qualifier)
        if real:
            contributing.add(real)
    if has_unqualified:
        # Cannot attribute unqualified columns; be conservative and treat all
        # query tables as contributing so we never false-positive on grain.
        return set(alias_map.values())
    return contributing


def _fk_edges_among(
    schema: Optional[DatabaseSchema], table_names: Set[str]
) -> Dict[str, Set[str]]:
    """Undirected FK adjacency restricted to the given tables."""
    adj: Dict[str, Set[str]] = {t: set() for t in table_names}
    if schema is None:
        return adj
    fk_index = {
        t.table_name.lower(): t for t in schema.tables
    }
    for name in table_names:
        table = fk_index.get(name)
        if table is None:
            continue
        for fk in table.foreign_keys:
            ref = fk.referenced_table.lower()
            if ref in table_names:
                adj[name].add(ref)
                adj[ref].add(name)
    return adj


def _connected_components(table_names: Set[str], adj: Dict[str, Set[str]]) -> int:
    seen: Set[str] = set()
    components = 0
    for start in table_names:
        if start in seen:
            continue
        components += 1
        stack = [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(adj.get(node, set()) - seen)
    return components


def _is_bridge(
    candidate: str,
    contributing: Set[str],
    adj: Dict[str, Set[str]],
) -> bool:
    """True when removing `candidate` disconnects any contributing tables."""
    others = {t for t in contributing if t != candidate}
    if len(others) < 2:
        return False
    reduced = {
        t: {n for n in neighbors if n != candidate}
        for t, neighbors in adj.items()
        if t != candidate
    }
    return _connected_components(others, reduced) > 1


def _grain_aggregates(ast: exp.Expression) -> List[exp.Func]:
    """COUNT/SUM nodes — the aggregates whose result changes under row
    multiplication (AVG/MIN/MAX are intentionally excluded)."""
    return [
        node
        for node in ast.walk()
        if isinstance(node, exp.Func) and isinstance(node, _GRAIN_SENSITIVE_AGGREGATES)
    ]


def _distinct_protected(
    func: exp.Func, contributing: Set[str], alias_map: Dict[str, str]
) -> bool:
    """
    True only for COUNT(DISTINCT col) where `col` belongs to a contributing
    table: deduplication demonstrably protects that entity's grain.
    SUM(DISTINCT ...) never qualifies — DISTINCT applies to values, not rows.
    """
    if not isinstance(func, exp.Count) or func.find(exp.Distinct) is None:
        return False
    for column in func.find_all(exp.Column):
        real = alias_map.get((column.table or "").lower())
        if real and real in contributing:
            return True
    return False


def _fk_edge_label(
    table_name: str,
    query_tables: Set[str],
    schema: Optional[DatabaseSchema],
) -> Optional[str]:
    """'child.fk_col → parent.ref_col' for the first FK from `table_name`
    into the query, used to make diagnostics actionable."""
    if schema is None:
        return None
    table = next(
        (t for t in schema.tables if t.table_name.lower() == table_name), None
    )
    if table is None:
        return None
    for fk in table.foreign_keys:
        ref = fk.referenced_table.lower()
        if ref in query_tables:
            return f"{table_name}.{fk.column} → {ref}.{fk.referenced_column}"
    return None


def _has_child_fk_into(
    table_name: str,
    query_tables: Set[str],
    schema: Optional[DatabaseSchema],
) -> bool:
    """True when `table_name` holds a foreign key referencing a query table
    (i.e., it sits on the 'many' side and can multiply parent rows)."""
    if schema is None:
        return False
    table = next(
        (t for t in schema.tables if t.table_name.lower() == table_name), None
    )
    if table is None:
        return False
    return any(
        fk.referenced_table.lower() in query_tables for fk in table.foreign_keys
    )


def verify_semantic_sql(
    sql: str,
    *,
    understanding: QuestionUnderstandingResult,
    question: str,
    schema: Optional[DatabaseSchema] = None,
) -> List[SemanticDiagnostic]:
    """
    Return semantic diagnostics for a validator-accepted SELECT.

    `sql` must already have passed SQLValidator; this function only reads its
    AST. Diagnostics with severity "error" are definite, question-scoped
    semantic problems suitable for the bounded correction loop; "warning"
    diagnostics are advisory and must not block a valid result.
    """
    diagnostics: List[SemanticDiagnostic] = []
    try:
        ast = sqlglot.parse_one(sql, dialect="postgres")
    except Exception:
        return diagnostics  # structural problems are the validator's job

    query_tables = _query_tables(ast)
    if not query_tables:
        return diagnostics
    query_set = set(query_tables)
    alias_map = _alias_map(ast)
    adj = _fk_edges_among(schema, query_set)

    # E1 — disconnected join graph (definite structural flaw).
    if len(query_set) > 1 and _connected_components(query_set, adj) > 1:
        diagnostics.append(
            SemanticDiagnostic(
                severity="error",
                code="disconnected_join_graph",
                message=(
                    "Joined tables are not connected by declared foreign-key "
                    "relationships; the query mixes unrelated entities."
                ),
                tables=sorted(query_set),
            )
        )

    contributing = _contributing_tables(ast, alias_map)
    non_contributing = sorted(query_set - contributing)

    # Grain-sensitive aggregates: COUNT/SUM change under row multiplication;
    # AVG/MIN/MAX do not and are excluded.
    grain_funcs = _grain_aggregates(ast)
    has_count_or_sum = bool(grain_funcs)
    # Suppress the definite error only when EVERY grain-sensitive aggregate is
    # a DISTINCT-protected COUNT over a contributing entity's column.
    grain_protected = bool(grain_funcs) and all(
        _distinct_protected(f, contributing, alias_map) for f in grain_funcs
    )

    content_tokens = _question_content_tokens(question or understanding.question)
    compound_tokens = _question_compound_tokens(question or understanding.question)
    relevant_names = {
        rt.table_name.lower() for rt in understanding.relevant_tables
    }

    for table_name in non_contributing:
        # W1 — non-contributing join (advisory).
        diagnostics.append(
            SemanticDiagnostic(
                severity="warning",
                code="non_contributing_join",
                message=(
                    f"Table '{table_name}' is joined but none of its columns "
                    "are used outside the join condition; verify the join is "
                    "intentional."
                ),
                tables=[table_name],
            )
        )

        # E2 — grain-multiplying non-contributing child join.
        id_tokens = _identifier_tokens(table_name)
        mentioned = bool(id_tokens & content_tokens) or bool(
            id_tokens & compound_tokens
        )
        child_side = _has_child_fk_into(table_name, query_set, schema)
        inner_join = any(
            isinstance(j, exp.Join)
            and (j.this.name or "").lower() == table_name
            and j.args.get("side") in (None, "INNER")
            and j.args.get("kind") in (None, "INNER")
            for j in ast.find_all(exp.Join)
        )
        if (
            has_count_or_sum
            and not grain_protected
            and child_side
            and inner_join
            and not mentioned
            and not _is_bridge(table_name, contributing, adj)
        ):
            edge = _fk_edge_label(table_name, query_set, schema)
            edge_note = f" via {edge}" if edge else ""
            diagnostics.append(
                SemanticDiagnostic(
                    severity="error",
                    code="grain_multiplying_join",
                    message=(
                        f"INNER JOIN to '{table_name}'{edge_note} contributes "
                        "no requested columns and can multiply COUNT/SUM "
                        "results; remove it or use its columns if the join "
                        "is intentional."
                    ),
                    tables=[table_name],
                )
            )

    # W2 — aggregate reads a column from a table outside the analysis scope.
    for func in ast.find_all(exp.Func):
        if not isinstance(func, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)):
            continue
        for column in func.find_all(exp.Column):
            real = alias_map.get((column.table or "").lower())
            if real and real not in relevant_names:
                diagnostics.append(
                    SemanticDiagnostic(
                        severity="warning",
                        code="aggregate_table_outside_analysis",
                        message=(
                            f"Aggregate reads '{real}.{column.name}' but "
                            f"'{real}' was not identified as relevant to the "
                            "question."
                        ),
                        tables=[real],
                    )
                )
                break

    return diagnostics


def semantic_error_summary(diagnostics: List[SemanticDiagnostic]) -> str:
    """One-line sanitized summary of error-severity diagnostics."""
    errors = [d for d in diagnostics if d.severity == "error"]
    if not errors:
        return ""
    return "SemanticVerificationError: " + "; ".join(d.message for d in errors)


__all__ = ["SemanticDiagnostic", "semantic_error_summary", "verify_semantic_sql"]
