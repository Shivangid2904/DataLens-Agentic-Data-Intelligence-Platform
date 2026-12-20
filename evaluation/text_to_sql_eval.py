"""
evaluation/text_to_sql_eval.py
DataLens Stage 7, Wave 5 — Text-to-SQL benchmark evaluation logic.

Pure, offline-testable functions for:
  - loading and validating the benchmark dataset,
  - comparing executor results against materialized ground truth,
  - aggregating pipeline metrics,
  - categorizing failures.

No database or LLM access happens here; the runner supplies the data.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DATASET_PATH = (
    Path(__file__).resolve().parent / "datasets" / "text_to_sql_benchmark.json"
)

VALID_CATEGORIES = frozenset(
    {
        "simple_select",
        "aggregation_groupby",
        "joins",
        "multi_table_analysis",
        "sorting_ranking_limit",
        "date_conditional",
        "complex_analytical",
    }
)

EXPECTED_CATEGORY_COUNTS = {
    "simple_select": 5,
    "aggregation_groupby": 5,
    "joins": 5,
    "multi_table_analysis": 5,
    "sorting_ranking_limit": 4,
    "date_conditional": 3,
    "complex_analytical": 3,
}

_NUMERIC_TOLERANCE = 1e-6


# ── Dataset loading & validation ──────────────────────────────────────────────


def load_benchmark_dataset(path: Path = DATASET_PATH) -> Dict[str, Any]:
    """Load the benchmark JSON document."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate_dataset(
    dataset: Dict[str, Any],
    *,
    known_tables: Optional[Iterable[str]] = None,
    known_columns: Optional[Dict[str, Iterable[str]]] = None,
) -> List[str]:
    """
    Structural validation of the benchmark dataset. Returns a list of issues
    (empty when valid). When `known_tables`/`known_columns` are supplied,
    expected tables/columns and reference SQL identifiers are checked against
    the real schema catalog.
    """
    issues: List[str] = []
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        return ["dataset has no cases"]

    ids = [c.get("id") for c in cases]
    if len(ids) != len(set(ids)):
        issues.append("duplicate case ids")

    # Stage 13: datasets may declare their own cardinality expectations.
    # Absent declarations fall back to the original 30-case Chinook rules.
    expected_total = dataset.get("expected_case_count", 30)
    expected_categories = dataset.get("expected_category_counts") or EXPECTED_CATEGORY_COUNTS
    if len(cases) != expected_total:
        issues.append(f"expected {expected_total} cases, found {len(cases)}")

    category_counts: Dict[str, int] = {}
    tables_lower = {t.lower() for t in known_tables} if known_tables else None
    columns_lower = (
        {t.lower(): {c.lower() for c in cols} for t, cols in known_columns.items()}
        if known_columns
        else None
    )

    required_fields = (
        "id",
        "question",
        "category",
        "difficulty",
        "expected_status",
        "reference_sql",
    )
    for case in cases:
        cid = case.get("id", "<no-id>")
        for field in required_fields:
            if field not in case:
                issues.append(f"{cid}: missing field '{field}'")
        if case.get("category") not in VALID_CATEGORIES:
            issues.append(f"{cid}: unknown category '{case.get('category')}'")
        else:
            category_counts[case["category"]] = category_counts.get(case["category"], 0) + 1
        if not isinstance(case.get("question"), str) or not case["question"].strip():
            issues.append(f"{cid}: empty question")
        if not isinstance(case.get("reference_sql"), str) or not case["reference_sql"].strip():
            issues.append(f"{cid}: missing reference_sql")
        if case.get("expected_status") not in ("supported", "ambiguous", "unsupported"):
            issues.append(f"{cid}: invalid expected_status '{case.get('expected_status')}'")
        if tables_lower is not None:
            for table in case.get("expected_tables", []):
                if table.lower() not in tables_lower:
                    issues.append(f"{cid}: expected_table '{table}' not in schema")
            for col_ref in case.get("expected_columns", []):
                if "." in col_ref:
                    t, c = col_ref.split(".", 1)
                    if columns_lower is not None:
                        if t.lower() not in columns_lower:
                            issues.append(f"{cid}: expected_column table '{t}' not in schema")
                        elif c.lower() not in columns_lower[t.lower()]:
                            issues.append(f"{cid}: expected_column '{col_ref}' not in schema")
        if case.get("expected_status") == "supported":
            expected = case.get("expected_result")
            if expected is not None and not (
                isinstance(expected, dict)
                and isinstance(expected.get("columns"), list)
                and isinstance(expected.get("rows"), list)
            ):
                issues.append(f"{cid}: malformed expected_result")

    for cat, expected_count in expected_categories.items():
        actual = category_counts.get(cat, 0)
        if actual != expected_count:
            issues.append(
                f"category '{cat}': expected {expected_count} cases, found {actual}"
            )
    return issues


# ── Result comparison ─────────────────────────────────────────────────────────


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numbers_equal(a: Any, b: Any) -> bool:
    if _is_number(a) and _is_number(b):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=_NUMERIC_TOLERANCE)
    return a == b


def _normalize_cell(value: Any) -> Any:
    """Normalize one result cell for comparison (None stays None)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and value == "":
        return value
    return value


def _cell_key(value: Any) -> str:
    """Stable serializable key for multiset comparison."""
    if value is None:
        return "<NULL>"
    if _is_number(value):
        return f"num:{float(value):.10g}"
    return f"str:{value!r}"


def _align_columns(
    expected_columns: Sequence[str],
    actual_columns: Sequence[str],
    *,
    allow_extra_columns: bool = False,
) -> Tuple[Optional[List[int]], str]:
    """
    Map expected column positions onto actual column positions.

    Returns (index_map, mode). index_map[i] is the actual index for expected
    column i, or None when structures are incompatible.

    With `allow_extra_columns=True`, when the actual result has MORE columns
    than expected, expected columns are matched by name (case-insensitive)
    against the actual columns and extras are ignored. If any expected
    column name is absent, alignment fails — extra columns are never allowed
    to mask a missing requested column.
    """
    if allow_extra_columns and len(actual_columns) > len(expected_columns):
        act_norm = [c.strip().lower() for c in actual_columns]
        index_map = []
        for name in expected_columns:
            target = name.strip().lower()
            if target in act_norm:
                index_map.append(act_norm.index(target))
            else:
                return None, "expected_column_missing"
        return index_map, "name_projected"
    if len(expected_columns) != len(actual_columns):
        return None, "column_count_mismatch"
    exp_norm = [c.strip().lower() for c in expected_columns]
    act_norm = [c.strip().lower() for c in actual_columns]
    if exp_norm == act_norm:
        return list(range(len(exp_norm))), "name_ordered"
    if sorted(exp_norm) == sorted(act_norm):
        return [act_norm.index(name) for name in exp_norm], "name_reordered"
    # Different labels but same arity: compare positionally. Column naming is
    # not semantically meaningful for result correctness.
    return list(range(len(exp_norm))), "positional"


def compare_results(
    expected: Dict[str, Any],
    actual_columns: Sequence[str],
    actual_rows: Sequence[Sequence[Any]],
    *,
    order_sensitive: bool = False,
    allow_extra_columns: bool = False,
) -> Dict[str, Any]:
    """
    Compare executor output against materialized ground truth.

    `expected` is the dataset's expected_result dict:
        {"columns": [...], "rows": [[...], ...]}

    `allow_extra_columns` selects the non-default comparison policy: actual
    results with additional columns are projected onto the expected columns
    by name before comparison. Default (False) requires exact column-count
    equality. Neither policy hides wrong values, missing requested columns,
    duplicate rows, or incorrect ordering.

    Returns {"match": bool, "mode": str, "reason": str|None, "details": {...}}.
    """
    exp_columns = [str(c) for c in expected.get("columns", [])]
    exp_rows = [list(r) for r in expected.get("rows", [])]

    index_map, mode = _align_columns(
        exp_columns, list(actual_columns), allow_extra_columns=allow_extra_columns
    )
    if index_map is None:
        reason = (
            "expected column name absent from actual result"
            if mode == "expected_column_missing"
            else f"column count mismatch: expected {len(exp_columns)}, got {len(actual_columns)}"
        )
        return {"match": False, "mode": mode, "reason": reason}

    projected_actual = [
        [_normalize_cell(row[i]) if i < len(row) else None for i in index_map]
        for row in actual_rows
    ]
    projected_expected = [
        [_normalize_cell(row[i]) if i < len(row) else None for i in range(len(index_map))]
        for row in exp_rows
    ]

    if len(projected_actual) != len(projected_expected):
        return {
            "match": False,
            "mode": mode,
            "reason": f"row count mismatch: expected {len(projected_expected)}, got {len(projected_actual)}",
            "details": {
                "expected_rows": len(projected_expected),
                "actual_rows": len(projected_actual),
            },
        }

    if order_sensitive:
        mismatches = [
            i
            for i, (er, ar) in enumerate(zip(projected_expected, projected_actual))
            if not all(_numbers_equal(e, a) for e, a in zip(er, ar))
        ]
        if mismatches:
            return {
                "match": False,
                "mode": mode,
                "reason": f"ordered row mismatch at row indices {mismatches[:5]}",
                "details": {"first_mismatch": mismatches[0]},
            }
        return {"match": True, "mode": mode, "reason": None}

    # Order-insensitive: multiset comparison on normalized cell keys.
    def row_key(row: Sequence[Any]) -> Tuple[str, ...]:
        return tuple(_cell_key(c) for c in row)

    exp_keys = sorted(row_key(r) for r in projected_expected)
    act_keys = sorted(row_key(r) for r in projected_actual)
    if exp_keys != act_keys:
        return {
            "match": False,
            "mode": mode,
            "reason": "unordered row multiset mismatch",
            "details": {
                "expected_only": [k for k in exp_keys if k not in act_keys][:5],
                "actual_only": [k for k in act_keys if k not in exp_keys][:5],
            },
        }
    return {"match": True, "mode": mode, "reason": None}


# ── Failure categorization ────────────────────────────────────────────────────

_VALIDATION_CATEGORY = {
    "SQLParseError": "sql_syntax_failure",
    "UnknownTableError": "missing_or_disallowed_table",
    "UnknownColumnError": "missing_column",
    "AmbiguousColumnError": "ambiguous_column",
    "InvalidRelationshipError": "incorrect_join",
    "DangerousFunctionError": "dangerous_function_rejected",
    "MultipleStatementError": "multiple_statements",
    "DestructiveStatementError": "dml_ddl_rejected",
    "SelectIntoError": "select_into_rejected",
    "RowLockingError": "row_locking_rejected",
    "SystemSchemaAccessError": "system_schema_rejected",
    "UnsupportedSchemaError": "unsupported_schema_rejected",
    "UnsafeLimitError": "unsafe_limit_rejected",
    "SemanticVerificationError": "semantic_verification_failure",
}


def categorize_failure(case_result: Dict[str, Any]) -> str:
    """
    Map a per-case result record to a failure category. Returns "success"
    for end-to-end correct cases and a category string otherwise.
    """
    if case_result.get("result_match"):
        return "success"
    status = case_result.get("status")
    if status in ("ambiguous", "unsupported", "invalid"):
        return "question_understanding_or_classification"
    if status == "generation_failed":
        return "llm_generation_failure"
    if status == "validation_failed":
        error_type = (case_result.get("validation_error") or "").split(":", 1)[0].strip()
        return _VALIDATION_CATEGORY.get(error_type, "validation_rejection")
    if case_result.get("execution_error"):
        return "execution_failure"
    if case_result.get("validation_status") == "valid":
        return "result_mismatch"
    return "pipeline_failure"


# ── Metrics ───────────────────────────────────────────────────────────────────


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """Return numerator/denominator, or None when the denominator is empty."""
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def _p95(values: Sequence[float]) -> Optional[float]:
    """Nearest-rank p95; None for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[idx], 3)


def aggregate_metrics(case_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate per-case records into the Wave 5 metric set.

    Every metric carries an explicit denominator so skipped/unexecuted cases
    are never silently counted as failures or successes.
    """
    total = len(case_results)
    evaluated = [c for c in case_results if c.get("evaluated", True)]
    n_eval = len(evaluated)

    # ── A. Question understanding ──────────────────────────────────────────
    reached_llm = [
        c
        for c in evaluated
        if c.get("expected_status", "supported") == "supported"
        and c.get("status") not in ("ambiguous", "unsupported", "invalid")
        and (c.get("attempts") or 0) > 0
    ]
    supported_cases = [
        c for c in evaluated if c.get("expected_status", "supported") == "supported"
    ]
    classified_cases = [
        c for c in evaluated if c.get("expected_status") != "supported"
    ]

    def _tables_hit(c: Dict[str, Any]) -> bool:
        expected = {t.lower() for t in c.get("expected_tables", [])}
        actual = {t.lower() for t in c.get("relevant_tables", [])}
        return expected <= actual

    def _columns_hit(c: Dict[str, Any]) -> bool:
        expected = {col.lower() for col in c.get("expected_columns", [])}
        actual = {col.lower() for col in c.get("relevant_columns", [])}
        return expected <= actual

    table_hits = sum(1 for c in reached_llm if _tables_hit(c))
    column_hits = sum(1 for c in reached_llm if _columns_hit(c))
    classification_hits = sum(
        1
        for c in classified_cases
        if (c.get("status") in ("ambiguous", "unsupported", "invalid"))
        == (c.get("expected_status") != "supported")
    )

    # ── B. SQL generation ───────────────────────────────────────────────────
    llm_called = [c for c in evaluated if (c.get("attempts") or 0) > 0]
    gen_success = [c for c in evaluated if c.get("status") == "success"]
    validation_pass = [c for c in evaluated if c.get("validation_status") == "valid"]

    # ── C. Correction loop ──────────────────────────────────────────────────
    initial_success = [c for c in gen_success if (c.get("attempts") or 0) == 1]
    corrected_success = [c for c in gen_success if (c.get("attempts") or 0) > 1]
    needed_correction = [
        c for c in evaluated if (c.get("attempts") or 0) > 1 or c.get("correction_attempted")
    ]
    exhausted = [
        c
        for c in evaluated
        if c.get("status") == "validation_failed"
        and (c.get("attempts") or 0) >= 3
    ]
    attempts_values = [float(c.get("attempts") or 0) for c in evaluated]

    # ── D. Execution & results ──────────────────────────────────────────────
    validated = [c for c in evaluated if c.get("validation_status") == "valid"]
    executed = [c for c in validated if c.get("executed")]
    exec_success = [c for c in executed if not c.get("execution_error")]
    result_match = [c for c in exec_success if c.get("result_match")]
    semantic_match = [c for c in exec_success if c.get("semantic_match", c.get("result_match"))]

    # ── E. Performance ──────────────────────────────────────────────────────
    gen_latencies = [
        float(c["duration_ms"]) for c in evaluated if c.get("duration_ms") is not None
    ]
    e2e_latencies = [
        float(c["e2e_ms"]) for c in evaluated if c.get("e2e_ms") is not None
    ]
    corrected_latencies = [
        float(c["duration_ms"])
        for c in needed_correction
        if c.get("duration_ms") is not None
    ]
    non_corrected_latencies = [
        lat
        for c, lat in zip(
            [c for c in evaluated if c.get("duration_ms") is not None],
            gen_latencies,
        )
        if not c.get("correction_attempted")
    ]

    metrics: Dict[str, Any] = {
        "totals": {
            "cases": total,
            "evaluated": n_eval,
            "skipped": total - n_eval,
        },
        "question_understanding": {
            "supported_detection_rate": _ratio(len(reached_llm), len(supported_cases)),
            "supported_cases": len(supported_cases),
            "reached_generation": len(reached_llm),
            "relevant_table_accuracy": _ratio(table_hits, len(reached_llm)),
            "relevant_table_hits": table_hits,
            "relevant_column_accuracy": _ratio(column_hits, len(reached_llm)),
            "relevant_column_hits": column_hits,
            "classification_accuracy": _ratio(classification_hits, len(classified_cases)),
            "classified_cases": len(classified_cases),
        },
        "sql_generation": {
            "generation_success_rate": _ratio(len(gen_success), n_eval),
            "llm_calls": len(llm_called),
            "validation_success_rate": _ratio(len(validation_pass), len(llm_called)),
            "schema_grounding_pass_rate": _ratio(len(validation_pass), len(llm_called)),
        },
        "correction_loop": {
            "initial_generation_success_rate": _ratio(len(initial_success), n_eval),
            "correction_success_rate": _ratio(len(corrected_success), len(needed_correction)),
            "questions_requiring_correction": len(needed_correction),
            "questions_exhausting_attempts": len(exhausted),
            "average_attempts": _mean(attempts_values),
            "max_attempts_observed": max(attempts_values) if attempts_values else 0,
        },
        "execution_results": {
            "execution_success_rate": _ratio(len(exec_success), len(validated)),
            "validated_sql_count": len(validated),
            "executed_count": len(executed),
            "exact_result_accuracy": _ratio(len(result_match), n_eval),
            "semantic_result_accuracy": _ratio(len(semantic_match), n_eval),
            "end_to_end_success_rate": _ratio(len(result_match), n_eval),
            "result_match_count": len(result_match),
        },
        "performance": {
            "avg_generation_latency_ms": _mean(gen_latencies),
            "p95_generation_latency_ms": _p95(gen_latencies),
            "avg_attempts": _mean(attempts_values),
            "avg_end_to_end_latency_ms": _mean(e2e_latencies),
            "p95_end_to_end_latency_ms": _p95(e2e_latencies),
            "avg_correction_latency_ms": _mean(corrected_latencies),
            "avg_non_correction_latency_ms": _mean(non_corrected_latencies),
            "correction_overhead_ms": (
                round(
                    (_mean(corrected_latencies) or 0.0)
                    - (_mean(non_corrected_latencies) or 0.0),
                    3,
                )
                if corrected_latencies and non_corrected_latencies
                else None
            ),
        },
    }

    # Per-category breakdown of end-to-end success.
    by_category: Dict[str, Dict[str, int]] = {}
    for c in evaluated:
        cat = c.get("category", "unknown")
        bucket = by_category.setdefault(cat, {"total": 0, "success": 0})
        bucket["total"] += 1
        if c.get("result_match"):
            bucket["success"] += 1
    metrics["per_category"] = {
        cat: {
            "total": b["total"],
            "success": b["success"],
            "success_rate": _ratio(b["success"], b["total"]),
        }
        for cat, b in sorted(by_category.items())
    }
    return metrics


def failure_analysis(case_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Group failures by category with example case ids."""
    categories: Dict[str, List[str]] = {}
    for c in case_results:
        cat = categorize_failure(c)
        if cat == "success":
            continue
        categories.setdefault(cat, []).append(c.get("id", "?"))
    return {
        cat: {"count": len(ids), "cases": ids}
        for cat, ids in sorted(categories.items(), key=lambda kv: -len(kv[1]))
    }


# ── Chinook DDL catalog (offline schema source for dataset validation) ────────

_CHINOOK_DDL_PATH = (
    Path(__file__).resolve().parents[1]
    / "db"
    / "init"
    / "03_chinook_schema.sql"
)

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+(\w+)\s*\((.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)
_COLUMN_LINE_RE = re.compile(r"^\s*([a-zA-Z_]\w*)\s+")
_CONSTRAINT_STARTERS = {
    "primary",
    "foreign",
    "unique",
    "check",
    "constraint",
}
_FK_INLINE_RE = re.compile(
    r"REFERENCES\s+(\w+)\s*\(\s*(\w+)\s*\)", re.IGNORECASE
)


def parse_schema_ddl(path: Path) -> Dict[str, Any]:
    """
    Parse a CREATE TABLE DDL file into a catalog:
        {"tables": {name: [columns]}, "foreign_keys": [(table, col, ref_table, ref_col)]}
    Used for offline dataset/reference-SQL validation without a database.
    `path` selects the dataset's schema file (Chinook or OrbitIQ).
    """
    text = Path(path).read_text(encoding="utf-8")
    tables: Dict[str, List[str]] = {}
    foreign_keys: List[Tuple[str, str, str, str]] = []
    for match in _CREATE_TABLE_RE.finditer(text):
        table_name = match.group(1).lower()
        body = match.group(2)
        columns: List[str] = []
        for raw_line in body.splitlines():
            line = raw_line.split("--", 1)[0].strip().rstrip(",")
            if not line:
                continue
            col_match = _COLUMN_LINE_RE.match(line)
            if not col_match:
                continue
            first = col_match.group(1).lower()
            if first in _CONSTRAINT_STARTERS:
                continue
            columns.append(first)
            fk = _FK_INLINE_RE.search(line)
            if fk:
                foreign_keys.append(
                    (table_name, first, fk.group(1).lower(), fk.group(2).lower())
                )
        tables[table_name] = columns
    return {"tables": tables, "foreign_keys": foreign_keys}


def parse_chinook_schema_ddl(path: Path = _CHINOOK_DDL_PATH) -> Dict[str, Any]:
    """Backward-compatible alias for the Chinook DDL catalog."""
    return parse_schema_ddl(path)
