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
    - non_contributing_join: a JOINed table contributes no columns outside
      its join condition. Only tables that appear as genuine JOIN targets
      are considered — a lone FROM table (e.g. `SELECT COUNT(*) FROM t`)
      can never trigger this warning.
    - aggregate_table_outside_analysis: an aggregate reads a column from a
      table absent from the analyzer's relevant set.

  ERROR (definite, correctable) — additional:
    - ungrouped_column: a SELECT with GROUP BY projects a bare column that
      is neither grouped, aggregated, nor functionally dependent on a
      grouped primary key (PostgreSQL rejects such queries at execution).
    - extreme_value_subquery: a ranked "list the longest/shortest/top N"
      question is answered with WHERE col = (SELECT MAX/MIN ...), which
      returns only rows tied at the single extreme value instead of a
      ranked list.
    - nested_aggregate: an aggregate function contains another aggregate
      (e.g. AVG(COUNT(*))), which PostgreSQL rejects at execution.
    - missing_order_by: the analyzer inferred ordering intent (ranking or
      chronological series) but the SQL has no ORDER BY clause.

The verifier never executes SQL, never replaces SQLValidator, and only
reports diagnostics — the caller decides whether to feed them back into the
existing bounded correction loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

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


def _cte_names(ast: exp.Expression) -> Set[str]:
    """Names of CTEs defined in the query — they are not physical tables."""
    names: Set[str] = set()
    for cte in ast.find_all(exp.CTE):
        alias = cte.args.get("alias")
        name = getattr(alias, "name", None) or getattr(cte, "alias", None)
        if name:
            names.add(str(name).lower())
    return names


def _joined_table_names(
    ast: exp.Expression, alias_map: Dict[str, str], cte_names: Set[str]
) -> Set[str]:
    """
    Real table names that appear as direct JOIN targets.

    Only `exp.Table` join sources are resolved — subquery/derived-table
    joins and CTE references are excluded so the unused-join warning can
    never fire on a FROM clause or a non-physical source.
    """
    joined: Set[str] = set()
    for join in ast.find_all(exp.Join):
        source = join.this
        if not isinstance(source, exp.Table):
            continue
        name = (source.name or "").lower()
        if not name or name in cte_names:
            continue
        joined.add(alias_map.get(name, name))
    return joined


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


def _singular(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _table_mentioned(
    table_name: str,
    query_tables: Set[str],
    content_tokens: Set[str],
    compound_tokens: Set[str],
) -> bool:
    """
    True when the question plausibly refers to `table_name`.

    Two signals, both singularization-aware so 'organization' matches
    'organizations':
      - the full table name appears as a concatenated question form
        ("invoice line" -> invoiceline);
      - a *distinctive* identifier token appears in the question. A token
        shared with another query table (e.g. 'organization' shared by
        `organizations` and `organization_mri`) does not count — only tokens
        unique to this table (e.g. 'mri') establish an intentional mention.
    """
    if table_name in compound_tokens:
        return True
    # _identifier_tokens already contains the raw identifier plus its parts;
    # singularize everything so 'organizations' matches 'organization'.
    id_tokens = {_singular(t) for t in _identifier_tokens(table_name)}
    id_tokens.add(_singular(table_name))

    others: Set[str] = set()
    for other in query_tables:
        if other == table_name:
            continue
        for t in _identifier_tokens(other):
            others.add(_singular(t))
        others.add(_singular(other))

    distinctive = {t for t in id_tokens if t not in others} or id_tokens
    norm_content = {_singular(t) for t in content_tokens}
    norm_compound = {_singular(t) for t in compound_tokens}
    return bool(distinctive & norm_content) or bool(id_tokens & norm_compound)


# Aggregate/window expressions whose arguments are exempt from GROUP BY rules.
_AGG_FUNC_TYPES = tuple(
    t
    for t in (
        exp.Count,
        exp.Sum,
        exp.Avg,
        exp.Min,
        exp.Max,
        exp.Window,
        getattr(exp, "StringAgg", None),
        getattr(exp, "ArrayAgg", None),
    )
    if t is not None
)


def _inside_aggregate_or_window(column: exp.Column, select: exp.Select) -> bool:
    """True when the column sits inside an aggregate/window function."""
    current = column.parent
    while current is not None and current is not select:
        if isinstance(current, _AGG_FUNC_TYPES):
            return True
        current = current.parent
    return False


def _ungrouped_column_diagnostics(
    ast: exp.Expression,
    schema: Optional[DatabaseSchema],
    alias_map: Dict[str, str],
) -> List[SemanticDiagnostic]:
    """
    Detect SELECT projections that PostgreSQL would reject at execution:
    with GROUP BY present, every projected bare column must be grouped,
    aggregated, or functionally dependent on a grouped primary key.

    Conservative by design: columns that cannot be resolved to a physical
    table (derived tables, CTEs, ambiguous unqualified references) are never
    flagged. Requires the introspected schema for primary-key awareness.
    """
    diagnostics: List[SemanticDiagnostic] = []
    if schema is None:
        return diagnostics

    pk_by_table: Dict[str, Set[str]] = {
        t.table_name.lower(): {pk.lower() for pk in t.primary_keys}
        for t in schema.tables
    }
    cols_by_table: Dict[str, Set[str]] = {
        t.table_name.lower(): {c.name.lower() for c in t.columns}
        for t in schema.tables
    }

    try:
        root_scope = build_scope(ast)
    except Exception:
        return diagnostics
    if root_scope is None:
        return diagnostics
    scope_by_expr = {id(s.expression): s for s in root_scope.traverse()}

    for select in ast.find_all(exp.Select):
        group = select.args.get("group")
        if group is None or not group.expressions:
            continue
        scope = scope_by_expr.get(id(select))
        if scope is None:
            continue

        # alias -> physical table name for Table sources in this select
        src_table: Dict[str, str] = {}
        for alias, source in scope.sources.items():
            if isinstance(source, exp.Table):
                real = (source.name or "").lower()
                if real:
                    src_table[alias.lower()] = real

        def resolve(col: exp.Column) -> Optional[Tuple[str, str]]:
            name = (col.name or "").strip().lower()
            if not name:
                return None
            qualifier = (col.table or "").strip().lower()
            if qualifier:
                real = src_table.get(qualifier) or alias_map.get(qualifier)
                if real and name in cols_by_table.get(real, set()):
                    return real, name
                return None
            matches = {
                real
                for real, cols in cols_by_table.items()
                if name in cols and real in set(src_table.values())
            }
            if len(matches) == 1:
                return next(iter(matches)), name
            return None

        # Coverage sets from GROUP BY expressions.
        grouped_pairs: Set[Tuple[str, str]] = set()
        grouped_names: Set[str] = set()          # every column name in GROUP BY
        grouped_unqualified: Set[str] = set()    # names from unqualified refs
        covered_positions: Set[int] = set()      # ordinal / alias GROUP BY

        projections = list(select.expressions)
        alias_positions = {
            (p.alias_or_name or "").lower(): i
            for i, p in enumerate(projections, start=1)
            if isinstance(p, exp.Alias) and p.alias
        }

        for gexpr in group.expressions:
            if isinstance(gexpr, exp.Literal) and gexpr.is_int:
                try:
                    covered_positions.add(int(gexpr.this))
                except (TypeError, ValueError):
                    pass
                continue
            for col in gexpr.find_all(exp.Column):
                name = (col.name or "").strip().lower()
                if not name:
                    continue
                grouped_names.add(name)
                resolved = resolve(col)
                if resolved is not None:
                    grouped_pairs.add(resolved)
                elif not (col.table or "").strip():
                    grouped_unqualified.add(name)
                    pos = alias_positions.get(name)
                    if pos is not None:
                        covered_positions.add(pos)

        flagged: List[str] = []
        for idx, proj in enumerate(projections, start=1):
            if idx in covered_positions:
                continue
            target = proj.this if isinstance(proj, exp.Alias) else proj
            # Whole-expression match (e.g. GROUP BY date_trunc(...) and the
            # same expression projected): covered without per-column checks.
            if target.sql(dialect="postgres").lower() in {
                g.sql(dialect="postgres").lower() for g in group.expressions
            }:
                continue
            for column in target.find_all(exp.Column):
                if isinstance(column.this, exp.Star) or (column.name or "") == "*":
                    continue
                nearest = column.find_ancestor(exp.Select)
                if nearest is not None and nearest is not select:
                    continue  # belongs to a nested subquery — checked there
                if _inside_aggregate_or_window(column, select):
                    continue
                name = (column.name or "").strip().lower()
                resolved = resolve(column)
                covered = False
                if resolved is not None:
                    table, col_name = resolved
                    covered = (table, col_name) in grouped_pairs or (
                        col_name in grouped_unqualified
                    )
                    if not covered:
                        pks = pk_by_table.get(table, set())
                        covered = bool(pks) and pks <= {
                            c for t, c in grouped_pairs if t == table
                        }
                else:
                    # Unresolvable/derived source — stay silent unless the
                    # name itself is grouped (covers unqualified GROUP BY).
                    covered = name in grouped_names
                if not covered:
                    label = (
                        f"{(column.table or '').strip()}." if column.table else ""
                    ) + name
                    if label not in flagged:
                        flagged.append(label)

        if flagged:
            diagnostics.append(
                SemanticDiagnostic(
                    severity="error",
                    code="ungrouped_column",
                    message=(
                        "SELECT projects column(s) "
                        + ", ".join(f"'{c}'" for c in flagged[:4])
                        + " that are not in GROUP BY, not aggregated, and not "
                        "functionally dependent on a grouped key; PostgreSQL "
                        "will reject this query. Group them, aggregate them, "
                        "or remove them."
                    ),
                    tables=[],
                )
            )
    return diagnostics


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


# Ranked-list phrasing: superlative + list intent ("list the longest",
# "show the shortest", "top 10 most expensive"). Deliberately excludes bare
# "maximum/minimum" wording, where an equality subquery can be legitimate.
_RANKING_SUPERLATIVE_RE = re.compile(
    r"\b(?:longest|shortest|largest|smallest|highest|lowest|best|worst|"
    r"newest|oldest|cheapest|top|most|least)\b",
    re.IGNORECASE,
)
_RANKING_LIST_VERB_RE = re.compile(
    r"\b(?:list|show|give|find|display|get|top|rank)\b",
    re.IGNORECASE,
)


def _is_ranking_list_question(question: str) -> bool:
    q = question or ""
    return bool(
        _RANKING_SUPERLATIVE_RE.search(q) and _RANKING_LIST_VERB_RE.search(q)
    )


def _has_extreme_value_subquery(ast: exp.Expression) -> bool:
    """True when a WHERE clause equates a column to a MAX/MIN scalar
    subquery — the 'single extreme value' pattern that cannot return a
    ranked list."""
    for eq in ast.find_all(exp.EQ):
        sides = (eq.this, eq.expression)
        col_side = next((s for s in sides if isinstance(s, exp.Column)), None)
        sub_side = next(
            (
                s
                for s in sides
                if isinstance(s, (exp.Subquery, exp.Select))
            ),
            None,
        )
        if col_side is None or sub_side is None:
            continue
        if any(isinstance(f, (exp.Max, exp.Min)) for f in sub_side.find_all(exp.Func)):
            return True
    return False


# Aggregate node types checked for illegal same-scope nesting.
_NESTED_AGG_TYPES = (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)


def _same_scope_nested_aggregates(func: exp.Expression) -> List[exp.Expression]:
    """
    Aggregate nodes nested inside `func` within the SAME query block.

    PostgreSQL only rejects aggregates composed inside another aggregate at
    the same query level (AVG(COUNT(*))). Aggregates inside a subquery,
    derived table, or CTE argument are evaluated in an independent query
    scope and are perfectly legal — e.g. SUM((SELECT COUNT(*) FROM t)).
    The walk therefore never descends into exp.Subquery / exp.Select /
    exp.CTE boundaries.
    """
    nested: List[exp.Expression] = []
    stack = list(func.iter_expressions())
    while stack:
        node = stack.pop()
        if isinstance(node, (exp.Subquery, exp.Select, exp.CTE)):
            continue
        if isinstance(node, _NESTED_AGG_TYPES):
            nested.append(node)
        stack.extend(node.iter_expressions())
    return nested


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
    cte_names = _cte_names(ast)
    joined_tables = _joined_table_names(ast, alias_map, cte_names) - cte_names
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
        # W1 — non-contributing join (advisory). Only genuine JOIN targets
        # qualify: a table that merely sits in FROM (e.g. `SELECT COUNT(*)
        # FROM missions`) is the query subject, not an unused join.
        if table_name in joined_tables:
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
        mentioned = _table_mentioned(
            table_name, query_set, content_tokens, compound_tokens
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

    # E3 — ungrouped projected columns (execution-time SQL error).
    diagnostics.extend(_ungrouped_column_diagnostics(ast, schema, alias_map))

    # E4 — ranked-list question answered with a single-extreme-value filter.
    if _is_ranking_list_question(question or understanding.question) and (
        _has_extreme_value_subquery(ast)
    ):
        diagnostics.append(
            SemanticDiagnostic(
                severity="error",
                code="extreme_value_subquery",
                message=(
                    "The question asks for a ranked list, but the query "
                    "filters rows equal to a single MAX/MIN subquery result, "
                    "returning only ties at the extreme value. Use ORDER BY "
                    "on the ranking column with LIMIT instead."
                ),
                tables=[],
            )
        )

    # E6 — aggregate nested inside another aggregate at the SAME query
    # level (PostgreSQL rejects e.g. AVG(COUNT(*)) at execution time).
    # Aggregates inside subqueries/CTEs within the argument are separate
    # query scopes and are legal, so the scan stops at those boundaries.
    for func in ast.find_all(*_NESTED_AGG_TYPES):
        if _same_scope_nested_aggregates(func):
            diagnostics.append(
                SemanticDiagnostic(
                    severity="error",
                    code="nested_aggregate",
                    message=(
                        "Aggregate function "
                        f"'{func.sql_name()}' contains another aggregate "
                        "expression; PostgreSQL does not allow nested "
                        "aggregates. Compute the inner value in a subquery "
                        "or CTE first."
                    ),
                    tables=[],
                )
            )
            break

    # E5 — analyzer detected ordering intent but SQL has no ORDER BY.
    # Temporal series ("by decade"), rankings ("most", "top") and explicit
    # sort requests all set required_operations.order_by; dropping the
    # clause silently returns rows in arbitrary order.
    ops = getattr(understanding, "required_operations", None)
    if (
        ops is not None
        and getattr(ops, "order_by", False)
        and ast.find(exp.Order) is None
        # An equality-to-extreme subquery ("most recent" answered via
        # WHERE d = (SELECT MAX(d) ...)) legitimately needs no ORDER BY.
        and not _has_extreme_value_subquery(ast)
    ):
        diagnostics.append(
            SemanticDiagnostic(
                severity="error",
                code="missing_order_by",
                message=(
                    "The question implies an ordered result (ranking or "
                    "chronological series) but the query has no ORDER BY "
                    "clause; row order is undefined. Add ORDER BY on the "
                    "appropriate column."
                ),
                tables=[],
            )
        )

    # E7 — set-valued attribute question answered with per-record rows.
    # "Which launch site and country was used ..." asks for the distinct
    # set of attribute tuples; without DISTINCT/GROUP BY a join returns one
    # row per underlying record (e.g. per mission) instead.
    if getattr(ops, "distinct", False):
        selects = list(ast.find_all(exp.Select))
        has_distinct = any(
            (s.args.get("distinct") is not None)
            or any(isinstance(d, exp.Distinct) for d in s.expressions)
            for s in selects
        )
        has_group_by = ast.find(exp.Group) is not None
        if not has_distinct and not has_group_by:
            diagnostics.append(
                SemanticDiagnostic(
                    severity="error",
                    code="missing_distinct",
                    message=(
                        "The question asks for the distinct set of attribute "
                        "values used, but the query has no DISTINCT or GROUP "
                        "BY, so it returns one row per record. Add DISTINCT "
                        "or GROUP BY on the requested attributes."
                    ),
                    tables=[],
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
