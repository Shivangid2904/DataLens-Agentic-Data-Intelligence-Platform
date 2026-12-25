"""
backend/src/analytics/result_verification.py
DataLens Stage 10 Wave 2 — Deterministic post-execution result verification.

Answers: "did the returned rows actually answer the question?"

Design rules:
  - Warnings-only: diagnostics NEVER block a successfully executed query and
    NEVER trigger SQL retries. A legitimate empty result is reported as
    informational, not a failure.
  - Deterministic: structural checks, AST inspection of the *executed* SQL
    (sqlglot — same parser family as Stage 5/7), and question-token overlap.
    No LLM involvement.
  - Conservative: every check fires only on positive evidence; ambiguous
    cases produce no diagnostic.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import sqlglot
from pydantic import BaseModel, Field

from backend.src.agents.text_to_sql.question_understanding import (
    _split_identifier,
    _tokenize_question,
)

_TOP_N_RE = re.compile(
    r"\b(?:top|highest|largest|biggest|best|latest|most|least|bottom|"
    r"first|last)\s+(\d+)\b|\b(\d+)\s+(?:largest|highest|top|best)\b",
    re.IGNORECASE,
)
_AGGREGATE_WORDS_RE = re.compile(
    r"\b(?:how many|count|total|sum|average|avg|mean|revenue|spending|"
    r"sales|number of)\b",
    re.IGNORECASE,
)
_GROUPING_RE = re.compile(
    r"\b(?:per|by|for each|each|grouped by|broken down by)\s+([a-z][a-z ]{1,30})",
    re.IGNORECASE,
)


class VerificationDiagnostic(BaseModel):
    code: str
    severity: str  # "info" | "warning"
    message: str


class ResultVerification(BaseModel):
    row_count: int
    column_count: int
    is_empty: bool
    truncated: bool
    diagnostics: list[VerificationDiagnostic] = Field(default_factory=list)

    @property
    def has_warnings(self) -> bool:
        return any(d.severity == "warning" for d in self.diagnostics)


def _warn(code: str, message: str) -> VerificationDiagnostic:
    return VerificationDiagnostic(code=code, severity="warning", message=message)


def _info(code: str, message: str) -> VerificationDiagnostic:
    return VerificationDiagnostic(code=code, severity="info", message=message)


def _sqlglot_features(sql: Optional[str]) -> dict[str, Any]:
    """Extract ORDER BY / LIMIT / aggregate / GROUP BY presence from executed SQL."""
    features: dict[str, Any] = {
        "has_order_by": False,
        "has_limit": False,
        "limit_value": None,
        "has_aggregate": False,
        "has_group_by": False,
        "group_columns": [],
        "select_columns": [],
    }
    if not sql:
        return features
    try:
        ast = sqlglot.parse_one(sql, read="postgres")
    except Exception:
        return features
    features["has_order_by"] = ast.args.get("order") is not None
    limit = ast.args.get("limit")
    if limit is not None:
        features["has_limit"] = True
        expr = limit.expression
        if expr is not None and expr.is_int:
            features["limit_value"] = int(expr.this)
    selects = list(ast.find_all(sqlglot.exp.Select))
    for sel in selects:
        for e in sel.expressions:
            features["select_columns"].append(e.alias_or_name)
        if sel.args.get("group") is not None:
            features["has_group_by"] = True
            features["group_columns"].extend(
                _group_column_label(c) for c in sel.args["group"].expressions
            )
        for f in sel.find_all(sqlglot.exp.AggFunc):
            features["has_aggregate"] = True
    return features


def _group_column_label(expr: Any) -> str:
    """
    Human-readable label for a GROUP BY expression.

    `alias_or_name` strips table qualifiers (`artist.name` → `name`), which
    made grain matching blind to the entity being grouped (Stage 18.2 fix).
    Qualified columns keep `table.column` so question words like "artist"
    still match; non-column expressions fall back to alias_or_name.
    """
    if isinstance(expr, sqlglot.exp.Column) and expr.table:
        return f"{expr.table}.{expr.name}"
    return expr.alias_or_name


def _check_empty(row_count: int, truncated: bool) -> list[VerificationDiagnostic]:
    out: list[VerificationDiagnostic] = []
    if row_count == 0:
        out.append(_info(
            "empty_result",
            "The query executed successfully but returned zero rows; "
            "this may be a legitimate empty result.",
        ))
    if truncated:
        out.append(_warn(
            "truncated_result",
            "The result set was truncated at the execution row cap; "
            "aggregations over the full data may differ.",
        ))
    return out


def _check_column_relevance(
    question: str,
    columns: list[str],
    relevant_columns: Optional[list[str]],
) -> list[VerificationDiagnostic]:
    """Warn when result columns share no lexical overlap with the question."""
    if not columns:
        return []
    q_tokens = set(_tokenize_question(question or ""))
    col_names = {c.lower() for c in columns}
    col_tokens: set[str] = set()
    for c in columns:
        col_tokens.update(_split_identifier(c.lower()))
    relevant = {c.lower() for c in (relevant_columns or [])}
    relevant_names = {r.split(".")[-1] for r in relevant}

    overlap = (
        col_names & q_tokens
        or col_tokens & q_tokens
        or col_names & relevant_names
        or col_tokens & relevant_names
    )
    if not overlap and len(columns) > 1:
        return [_warn(
            "irrelevant_columns",
            "Result columns do not lexically overlap with the question or "
            "schema analysis; verify the query answers what was asked.",
        )]
    return []


def _check_top_n(question: str, features: dict[str, Any]) -> list[VerificationDiagnostic]:
    match = _TOP_N_RE.search(question or "")
    if not match:
        return []
    n = int(match.group(1) or match.group(2))
    problems: list[str] = []
    if not features["has_order_by"]:
        problems.append("no ORDER BY")
    if not features["has_limit"] or (
        features["limit_value"] is not None and features["limit_value"] > n
    ):
        problems.append(f"LIMIT not bounded to {n}")
    if problems:
        return [_warn(
            "top_n_mismatch",
            f"Question asks for a bounded top-{n} result, but the executed "
            f"SQL has {' and '.join(problems)}; results may not be the "
            "requested ranking.",
        )]
    return []


def _check_aggregation(question: str, features: dict[str, Any]) -> list[VerificationDiagnostic]:
    if not _AGGREGATE_WORDS_RE.search(question or ""):
        return []
    if not features["has_aggregate"]:
        return [_warn(
            "missing_aggregation",
            "The question asks for a count/total/average but the executed "
            "SQL contains no aggregate function; raw rows were returned "
            "instead of a measure.",
        )]
    return []


def _check_grain(question: str, features: dict[str, Any]) -> list[VerificationDiagnostic]:
    """Grouping questions should produce GROUP BY output at the asked grain."""
    match = _GROUPING_RE.search(question or "")
    if not match:
        return []
    grain_words = {
        w for w in re.findall(r"[a-z]+", match.group(1).lower())
        if len(w) > 2
    }
    if not grain_words:
        return []
    if not features["has_group_by"] and features["has_aggregate"]:
        return [_warn(
            "grain_mismatch",
            "The question asks for a per-group breakdown but the executed "
            "SQL aggregates without GROUP BY; results collapse to a single "
            "row instead of the requested grain.",
        )]
    if features["has_group_by"]:
        group_text = " ".join(features["group_columns"]).lower()
        if not any(w in group_text for w in grain_words):
            return [_warn(
                "grain_mismatch",
                "The executed SQL groups by columns that do not obviously "
                "match the requested breakdown; verify result grain.",
            )]
    return []


def verify_result(
    *,
    question: str,
    columns: list[str],
    rows: list[list[Any]],
    truncated: bool = False,
    generated_sql: Optional[str] = None,
    relevant_columns: Optional[list[str]] = None,
) -> ResultVerification:
    """
    Run all deterministic post-execution checks. Always returns a
    ResultVerification; diagnostics are warnings/info only.
    """
    diagnostics: list[VerificationDiagnostic] = []
    row_count = len(rows)
    features = _sqlglot_features(generated_sql)

    diagnostics += _check_empty(row_count, truncated)
    diagnostics += _check_column_relevance(question, columns, relevant_columns)
    diagnostics += _check_top_n(question, features)
    diagnostics += _check_aggregation(question, features)
    diagnostics += _check_grain(question, features)

    return ResultVerification(
        row_count=row_count,
        column_count=len(columns),
        is_empty=row_count == 0,
        truncated=truncated,
        diagnostics=diagnostics,
    )
