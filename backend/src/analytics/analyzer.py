"""
backend/src/analytics/analyzer.py
DataLens Stage 10 Wave 1 — Deterministic result analytics.

Pure functions over QueryResult-shaped data (columns + positional rows).
Never mutates the input; never executes SQL; never calls an LLM.

Produces:
  - per-column type inference (numeric | categorical | temporal |
    boolean | text | empty) from sampled cell values
  - numeric statistics (min/max/mean/sum/distinct_count)
  - KPI extraction for single-row aggregate results
  - basic trend direction for temporal-ordered numeric series
  - distribution summaries for low-cardinality categoricals
  - empty / truncated result flags
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from statistics import mean
from typing import Any, Optional

from pydantic import BaseModel, Field

# Sampling cap: inference and stats never scan more than this many rows.
_MAX_SAMPLE_ROWS = 500
_MIN_NUMERIC_ROWS = 3
_MIN_CATEGORICAL_DISTINCT = 2
_MAX_CATEGORICAL_DISTINCT = 20
_TREND_MIN_POINTS = 4

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ].*)?$")

ColumnKind = str  # numeric|categorical|temporal|boolean|text|empty


class NumericStats(BaseModel):
    min: float
    max: float
    mean: float
    sum: float
    count: int
    distinct_count: int


class ColumnProfile(BaseModel):
    name: str
    kind: ColumnKind
    null_count: int = 0
    numeric: Optional[NumericStats] = None
    temporal_min: Optional[str] = None
    temporal_max: Optional[str] = None
    distinct_count: Optional[int] = None
    top_values: list[tuple[str, int]] = Field(default_factory=list)


class KPI(BaseModel):
    label: str
    column: str
    value: float
    format: str = "number"  # number|currency|percent


class TrendInfo(BaseModel):
    column: str
    temporal_column: str
    direction: str  # increasing|decreasing|stable|insufficient
    first_half_mean: Optional[float] = None
    second_half_mean: Optional[float] = None


class AnalyticsResult(BaseModel):
    row_count: int
    column_count: int
    truncated: bool = False
    is_empty: bool = False
    columns: list[ColumnProfile] = Field(default_factory=list)
    kpis: list[KPI] = Field(default_factory=list)
    trends: list[TrendInfo] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ── Type inference ────────────────────────────────────────────────────────────


def _is_numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_temporal(v: Any) -> bool:
    if isinstance(v, (datetime, date)):
        return True
    return isinstance(v, str) and bool(_ISO_DATE_RE.match(v.strip()))


def _classify_column(name: str, values: list[Any]) -> tuple[ColumnKind, list[Any]]:
    """Classify a column from its non-null sampled values."""
    present = [v for v in values if v is not None]
    if not present:
        return "empty", present
    if all(isinstance(v, bool) for v in present):
        return "boolean", present
    if all(_is_numeric(v) for v in present):
        return "numeric", present
    if all(_is_temporal(v) for v in present):
        return "temporal", present
    # Mixed or text: low distinct ratio → categorical, else text.
    distinct = {str(v) for v in present}
    if 1 < len(distinct) <= _MAX_CATEGORICAL_DISTINCT and (
        len(distinct) / max(len(present), 1) <= 0.6
    ):
        return "categorical", present
    return "text", present


def _numeric_stats(values: list[Any]) -> Optional[NumericStats]:
    nums = [float(v) for v in values if _is_numeric(v) and math.isfinite(float(v))]
    if len(nums) < _MIN_NUMERIC_ROWS:
        return None
    return NumericStats(
        min=min(nums),
        max=max(nums),
        mean=mean(nums),
        sum=sum(nums),
        count=len(nums),
        distinct_count=len(set(nums)),
    )


def _top_values(values: list[Any], limit: int = 5) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for v in values:
        if v is None:
            continue
        key = str(v)
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]


def _profile_column(name: str, values: list[Any]) -> ColumnProfile:
    kind, present = _classify_column(name, values)
    null_count = len(values) - len(present)
    profile = ColumnProfile(
        name=name, kind=kind, null_count=null_count,
        distinct_count=len({str(v) for v in present}) if present else 0,
    )
    if kind == "numeric":
        profile.numeric = _numeric_stats(present)
    elif kind == "temporal":
        strs = sorted(str(v) for v in present)
        profile.temporal_min = strs[0]
        profile.temporal_max = strs[-1]
    elif kind in ("categorical", "text", "boolean") and profile.distinct_count is not None:
        if profile.distinct_count <= _MAX_CATEGORICAL_DISTINCT:
            profile.top_values = _top_values(present)
    return profile


# ── KPI / trend / distribution extraction ────────────────────────────────────


def _kpis(
    columns: list[ColumnProfile],
    rows: list[list[Any]],
    column_index: dict[str, int],
    row_count: int,
) -> list[KPI]:
    """Single-row results are treated as KPI cards for numeric columns."""
    if row_count != 1 or not rows:
        return []
    row = rows[0]
    kpis: list[KPI] = []
    for col in columns:
        if col.kind != "numeric":
            continue
        idx = column_index.get(col.name)
        if idx is None or idx >= len(row) or not _is_numeric(row[idx]):
            continue
        label = col.name.replace("_", " ").strip().title() or col.name
        kpis.append(KPI(label=label, column=col.name, value=float(row[idx])))
    return kpis


def _trends(
    columns: list[ColumnProfile], rows: list[list[Any]], column_index: dict[str, int]
) -> list[TrendInfo]:
    """Detect monotonic-ish direction for numeric columns ordered by a temporal column."""
    temporal_cols = [c for c in columns if c.kind == "temporal"]
    numeric_cols = [
        c for c in columns
        if c.kind == "numeric" and c.numeric is not None
    ]
    if not temporal_cols or not numeric_cols:
        return []
    t_idx = column_index[temporal_cols[0].name]
    ordered = sorted(
        rows,
        key=lambda r: str(r[t_idx]) if r[t_idx] is not None else "",
    )
    trends: list[TrendInfo] = []
    for col in numeric_cols[:3]:  # bound work
        n_idx = column_index[col.name]
        series = [
            float(r[n_idx]) for r in ordered
            if _is_numeric(r[n_idx])
        ]
        if len(series) < _TREND_MIN_POINTS:
            trends.append(TrendInfo(
                column=col.name,
                temporal_column=temporal_cols[0].name,
                direction="insufficient",
            ))
            continue
        half = len(series) // 2
        first_mean = mean(series[:half])
        second_mean = mean(series[half:])
        delta = second_mean - first_mean
        scale = max(abs(first_mean), abs(second_mean), 1e-9)
        if abs(delta) / scale < 0.02:
            direction = "stable"
        else:
            direction = "increasing" if delta > 0 else "decreasing"
        trends.append(TrendInfo(
            column=col.name,
            temporal_column=temporal_cols[0].name,
            direction=direction,
            first_half_mean=first_mean,
            second_half_mean=second_mean,
        ))
    return trends


# ── Public entry point ────────────────────────────────────────────────────────


def analyze_result(
    columns: list[str],
    rows: list[list[Any]],
    *,
    truncated: bool = False,
) -> AnalyticsResult:
    """
    Analyze a query result set. Accepts the QueryResult column/row layout
    directly so callers never need the executor's internals.
    """
    row_count = len(rows)
    notes: list[str] = []
    if truncated:
        notes.append("Result set was truncated at the execution row cap.")

    sampled = rows[:_MAX_SAMPLE_ROWS]
    column_values = [
        [row[i] if i < len(row) else None for row in sampled]
        for i in range(len(columns))
    ]
    profiles = [
        _profile_column(name, values)
        for name, values in zip(columns, column_values)
    ]
    column_index = {name: i for i, name in enumerate(columns)}

    result = AnalyticsResult(
        row_count=row_count,
        column_count=len(columns),
        truncated=truncated,
        is_empty=row_count == 0,
        columns=profiles,
    )
    if result.is_empty:
        notes.append("Query returned no rows; this may be a legitimate empty result.")
        result.notes = notes
        return result

    result.kpis = _kpis(profiles, sampled, column_index, row_count)
    result.trends = _trends(profiles, sampled, column_index)
    result.notes = notes
    return result
