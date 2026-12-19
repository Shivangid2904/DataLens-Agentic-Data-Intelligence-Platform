"""
backend/src/analytics/chart_spec.py
DataLens Stage 10 Wave 3 — Structured chart specification.

Deterministic, rule-based chart selection. No LLM involvement: the spec is
a pure function of the AnalyticsResult column profiles and the question.
The frontend renders `data` (column-name-keyed rows) verbatim — it never
needs to interpret SQL.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

from backend.src.analytics.analyzer import AnalyticsResult


class ChartType(str, Enum):
    BAR = "bar"
    LINE = "line"
    PIE = "pie"
    DONUT = "donut"
    SCATTER = "scatter"
    HISTOGRAM = "histogram"
    KPI = "kpi"
    TABLE = "table"


class AxisType(str, Enum):
    CATEGORY = "category"
    TEMPORAL = "temporal"
    NUMERIC = "numeric"


class DataFormat(str, Enum):
    NUMBER = "number"
    CURRENCY = "currency"
    PERCENT = "percent"
    DATE = "date"
    TEXT = "text"


class ChartAxis(BaseModel):
    field: str
    label: str
    type: AxisType = AxisType.CATEGORY


class YField(BaseModel):
    field: str
    label: str
    aggregate: Optional[str] = None  # e.g. "sum"|"avg"|"count" when known
    format: DataFormat = DataFormat.NUMBER


class ChartSpec(BaseModel):
    """Frontend-renderable chart contract (Stage 12 consumes verbatim)."""

    chart_type: ChartType
    title: str
    subtitle: Optional[str] = None
    x_axis: Optional[ChartAxis] = None
    y_axis: list[YField] = Field(default_factory=list)
    series_field: Optional[str] = None
    data: list[dict[str, Any]] = Field(default_factory=list)
    max_points: int = 200
    truncated: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    fallback_reason: Optional[str] = None

    @model_validator(mode="after")
    def _check_references(self) -> "ChartSpec":
        if self.data:
            keys = set(self.data[0].keys())
        else:
            keys = set()
        referenced = set()
        if self.x_axis:
            referenced.add(self.x_axis.field)
        referenced.update(y.field for y in self.y_axis)
        if self.series_field:
            referenced.add(self.series_field)
        missing = referenced - keys
        # Empty data cannot prove field absence — skip the check.
        if missing and self.data:
            raise ValueError(
                f"ChartSpec references fields absent from data: {sorted(missing)}"
            )
        return self


_CHART_MAX_POINTS = {
    ChartType.BAR: 50,
    ChartType.LINE: 500,
    ChartType.PIE: 12,
    ChartType.DONUT: 12,
    ChartType.SCATTER: 500,
    ChartType.HISTOGRAM: 50,
    ChartType.KPI: 8,
    ChartType.TABLE: 500,
}

_PIE_MAX_SLICES = 7
_SCATTER_MIN_ROWS = 10
_HISTOGRAM_MIN_ROWS = 30
_LINE_MIN_ROWS = 3
_BAR_MAX_CATEGORIES = 15


def _axis_type(kind: str) -> AxisType:
    return {
        "numeric": AxisType.NUMERIC,
        "temporal": AxisType.TEMPORAL,
        "categorical": AxisType.CATEGORY,
        "boolean": AxisType.CATEGORY,
        "text": AxisType.CATEGORY,
    }.get(kind, AxisType.CATEGORY)


def _label(name: str) -> str:
    return name.replace("_", " ").strip().title() or name


def _format_for(kind: str, name: str) -> DataFormat:
    lowered = name.lower()
    if kind == "temporal":
        return DataFormat.DATE
    if kind != "numeric":
        return DataFormat.TEXT
    if any(w in lowered for w in ("percent", "pct", "rate", "ratio")):
        return DataFormat.PERCENT
    if any(w in lowered for w in ("price", "total", "revenue", "cost", "amount", "value", "salary")):
        return DataFormat.CURRENCY
    return DataFormat.NUMBER


def _rows_to_dicts(
    columns: list[str], rows: list[list[Any]], limit: int
) -> tuple[list[dict[str, Any]], bool]:
    capped = rows[:limit]
    return (
        [
            {name: (row[i] if i < len(row) else None) for i, name in enumerate(columns)}
            for row in capped
        ],
        len(rows) > limit,
    )


def _table_spec(
    analytics: AnalyticsResult,
    columns: list[str],
    rows: list[list[Any]],
    question: str,
    reason: str,
) -> ChartSpec:
    data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.TABLE])
    return ChartSpec(
        chart_type=ChartType.TABLE,
        title=question.strip()[:120] or "Query results",
        x_axis=None,
        y_axis=[
            YField(field=c, label=_label(c), format=_format_for("text", c))
            for c in columns
        ],
        data=data,
        max_points=_CHART_MAX_POINTS[ChartType.TABLE],
        truncated=truncated or analytics.truncated,
        confidence=0.9,
        fallback_reason=reason,
    )


def select_chart_spec(
    analytics: AnalyticsResult,
    *,
    question: str,
    columns: list[str],
    rows: list[list[Any]],
) -> ChartSpec:
    """
    Deterministically choose a chart type from column profiles.

    Priority: kpi → scatter → line → bar → pie/donut → histogram → table.
    """
    profiles = {c.name: c for c in analytics.columns}
    names = [c.name for c in analytics.columns]

    def kind(n: str) -> str:
        return profiles[n].kind if n in profiles else "text"

    numerics = [n for n in names if kind(n) == "numeric"]
    temporals = [n for n in names if kind(n) == "temporal"]
    categoricals = [
        n for n in names
        if kind(n) in ("categorical", "boolean", "text")
    ]

    # Empty / degenerate → table.
    if analytics.is_empty or not names:
        return _table_spec(analytics, columns, rows, question, "empty result set")

    # KPI: single-row aggregate.
    if analytics.kpis and len(rows) == 1:
        data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.KPI])
        return ChartSpec(
            chart_type=ChartType.KPI,
            title=question.strip()[:120] or "Key metrics",
            y_axis=[
                YField(field=k.column, label=k.label, format=DataFormat(k.format))
                for k in analytics.kpis
            ],
            data=data,
            max_points=_CHART_MAX_POINTS[ChartType.KPI],
            truncated=truncated,
            confidence=0.95,
        )

    # Scatter: ≥2 numeric, no temporal dimension, enough points.
    if (
        len(numerics) >= 2
        and not temporals
        and len(rows) >= _SCATTER_MIN_ROWS
    ):
        x_name, y_name = numerics[0], numerics[1]
        data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.SCATTER])
        return ChartSpec(
            chart_type=ChartType.SCATTER,
            title=question.strip()[:120] or f"{_label(x_name)} vs {_label(y_name)}",
            x_axis=ChartAxis(field=x_name, label=_label(x_name), type=AxisType.NUMERIC),
            y_axis=[YField(field=y_name, label=_label(y_name), format=_format_for("numeric", y_name))],
            data=data,
            max_points=_CHART_MAX_POINTS[ChartType.SCATTER],
            truncated=truncated,
            confidence=0.8,
        )

    # Line: temporal x + numeric y.
    if temporals and numerics and len(rows) >= _LINE_MIN_ROWS:
        t_name = temporals[0]
        data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.LINE])
        return ChartSpec(
            chart_type=ChartType.LINE,
            title=question.strip()[:120] or f"{_label(numerics[0])} over time",
            x_axis=ChartAxis(field=t_name, label=_label(t_name), type=AxisType.TEMPORAL),
            y_axis=[
                YField(field=n, label=_label(n), format=_format_for("numeric", n))
                for n in numerics[:3]
            ],
            data=data,
            max_points=_CHART_MAX_POINTS[ChartType.LINE],
            truncated=truncated,
            confidence=0.85,
        )

    cat_with_measure = [
        c for c in categoricals
        if (profiles[c].distinct_count or 0) >= 2
    ]

    # Pie/donut: categorical proportions — only when the question or column
    # names signal a share/percentage, otherwise bar is the safer default.
    proportion_hint = any(
        w in (question or "").lower()
        for w in ("share", "percent", "proportion", "breakdown", "split", "distribution")
    )
    if (
        cat_with_measure
        and len(numerics) == 1
        and proportion_hint
        and len(rows) <= _PIE_MAX_SLICES * 4
    ):
        cat = cat_with_measure[0]
        measure = numerics[0]
        numeric_col = profiles[measure].numeric
        non_negative = numeric_col is None or numeric_col.min >= 0
        if (profiles[cat].distinct_count or 0) <= _PIE_MAX_SLICES and non_negative:
            wants_donut = "donut" in (question or "").lower()
            ctype = ChartType.DONUT if wants_donut else ChartType.PIE
            data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ctype])
            return ChartSpec(
                chart_type=ctype,
                title=question.strip()[:120] or f"{_label(measure)} share by {_label(cat)}",
                x_axis=ChartAxis(field=cat, label=_label(cat), type=_axis_type(kind(cat))),
                y_axis=[YField(field=measure, label=_label(measure), format=_format_for("numeric", measure))],
                data=data,
                max_points=_CHART_MAX_POINTS[ctype],
                truncated=truncated,
                confidence=0.7,
            )

    # Bar: categorical dimension + numeric measure.
    if cat_with_measure and numerics:
        cat = cat_with_measure[0]
        distinct = profiles[cat].distinct_count or 0
        if distinct <= _BAR_MAX_CATEGORIES:
            data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.BAR])
            return ChartSpec(
                chart_type=ChartType.BAR,
                title=question.strip()[:120] or f"{_label(numerics[0])} by {_label(cat)}",
                x_axis=ChartAxis(field=cat, label=_label(cat), type=_axis_type(kind(cat))),
                y_axis=[
                    YField(field=n, label=_label(n), format=_format_for("numeric", n))
                    for n in numerics[:3]
                ],
                data=data,
                max_points=_CHART_MAX_POINTS[ChartType.BAR],
                truncated=truncated,
                confidence=0.8,
            )

    # Histogram: single numeric column distribution.
    if len(names) == 1 and numerics and len(rows) >= _HISTOGRAM_MIN_ROWS:
        n = numerics[0]
        data, truncated = _rows_to_dicts(columns, rows, _CHART_MAX_POINTS[ChartType.HISTOGRAM])
        return ChartSpec(
            chart_type=ChartType.HISTOGRAM,
            title=question.strip()[:120] or f"Distribution of {_label(n)}",
            x_axis=ChartAxis(field=n, label=_label(n), type=AxisType.NUMERIC),
            y_axis=[],
            data=data,
            max_points=_CHART_MAX_POINTS[ChartType.HISTOGRAM],
            truncated=truncated,
            confidence=0.75,
        )

    return _table_spec(
        analytics, columns, rows, question,
        "no deterministic chart rule matched the result shape",
    )


def validate_chart_spec(spec: ChartSpec, available_columns: list[str]) -> list[str]:
    """
    Cross-check a ChartSpec against the result's column set and chart-type
    requirements. Returns a list of error strings (empty = valid).
    """
    errors: list[str] = []
    available = set(available_columns)
    fields = set()
    if spec.x_axis:
        fields.add(spec.x_axis.field)
    fields.update(y.field for y in spec.y_axis)
    if spec.series_field:
        fields.add(spec.series_field)
    missing = fields - available
    if missing:
        errors.append(f"unknown fields: {sorted(missing)}")

    t = spec.chart_type
    if t in (ChartType.PIE, ChartType.DONUT):
        if not spec.x_axis or spec.x_axis.type != AxisType.CATEGORY:
            errors.append(f"{t.value} requires a categorical x_axis")
        if len(spec.y_axis) != 1:
            errors.append(f"{t.value} requires exactly one y_axis field")
    elif t == ChartType.SCATTER:
        if not spec.x_axis or spec.x_axis.type != AxisType.NUMERIC:
            errors.append("scatter requires a numeric x_axis")
        if len(spec.y_axis) != 1:
            errors.append("scatter requires exactly one y_axis field")
    elif t == ChartType.LINE:
        if not spec.x_axis or spec.x_axis.type != AxisType.TEMPORAL:
            errors.append("line requires a temporal x_axis")
        if not spec.y_axis:
            errors.append("line requires at least one y_axis field")
    elif t == ChartType.BAR:
        if not spec.x_axis:
            errors.append("bar requires an x_axis")
        if not spec.y_axis:
            errors.append("bar requires at least one y_axis field")
    elif t == ChartType.KPI:
        if not spec.y_axis:
            errors.append("kpi requires at least one y_axis field")
    return errors
