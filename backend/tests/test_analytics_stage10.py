"""
backend/tests/test_analytics_stage10.py
DataLens Stage 10 — Analytics, result verification, ChartSpec, graph nodes.

All deterministic — no LLM, DB, or embedding model required.
"""

from __future__ import annotations

import pytest

from backend.src.analytics import (
    ChartType,
    analyze_result,
    select_chart_spec,
    validate_chart_spec,
    verify_result,
)
from backend.src.analytics.chart_spec import ChartSpec, YField
from backend.src.db.sql_executor import QueryResult
from backend.tests.test_sql_generation import FakeLLM, _json_sql, _schema
from backend.tests.test_graph_workflow import _cfg, _pipeline, FakeRetriever
from backend.src.graph.workflow import build_datalens_graph, run_question
from unittest.mock import AsyncMock


# ── Wave 1: column inference & analytics ──────────────────────────────────────


class TestColumnInference:
    def test_numeric_categorical_temporal_boolean(self):
        cols = ["amount", "country", "order_date", "flag"]
        rows = [
            [10.5, "US", "2024-01-01", True],
            [20.0, "UK", "2024-01-02", False],
            [30.0, "US", "2024-01-03", True],
            [40.0, "UK", "2024-01-04", False],
        ]
        res = analyze_result(cols, rows)
        kinds = {c.name: c.kind for c in res.columns}
        assert kinds["amount"] == "numeric"
        assert kinds["country"] == "categorical"
        assert kinds["order_date"] == "temporal"
        assert kinds["flag"] == "boolean"

    def test_numeric_stats(self):
        res = analyze_result(
            ["v"], [[1], [2], [3], [4], [5]]
        )
        stats = res.columns[0].numeric
        assert stats is not None
        assert stats.min == 1 and stats.max == 5
        assert stats.count == 5
        assert stats.distinct_count == 5

    def test_empty_result(self):
        res = analyze_result(["a", "b"], [])
        assert res.is_empty
        assert res.row_count == 0
        assert any("empty" in n.lower() for n in res.notes)

    def test_null_and_text_columns(self):
        res = analyze_result(
            ["note", "misc"],
            [["hello world foo", None], ["another long text", "x"], [None, "y"]],
        )
        kinds = {c.name: c.kind for c in res.columns}
        assert kinds["note"] in ("text", "categorical")
        assert res.columns[1].null_count == 1

    def test_does_not_mutate_input(self):
        rows = [[1, "a"], [2, "b"]]
        snapshot = [list(r) for r in rows]
        analyze_result(["n", "c"], rows)
        assert rows == snapshot


class TestKPIsAndTrends:
    def test_single_row_kpis(self):
        res = analyze_result(
            ["total_revenue", "order_count", "country"],
            [[12345.67, 42, "US"]],
        )
        assert len(res.kpis) == 2
        labels = {k.column for k in res.kpis}
        assert labels == {"total_revenue", "order_count"}
        assert res.kpis[0].value == 12345.67

    def test_multi_row_no_kpis(self):
        res = analyze_result(["v"], [[1], [2], [3]])
        assert res.kpis == []

    def test_trend_direction(self):
        rows = [
            [f"2024-01-0{i}", v]
            for i, v in enumerate([10, 20, 30, 40, 50, 60], start=1)
        ]
        res = analyze_result(["dt", "amount"], rows)
        assert len(res.trends) == 1
        assert res.trends[0].direction == "increasing"
        assert res.trends[0].temporal_column == "dt"

    def test_truncated_flag(self):
        res = analyze_result(["a"], [[1]], truncated=True)
        assert res.truncated
        assert any("truncat" in n.lower() for n in res.notes)


# ── Wave 2: result verification ───────────────────────────────────────────────


class TestResultVerification:
    def test_empty_is_info_not_error(self):
        v = verify_result(question="count artists", columns=["n"], rows=[])
        codes = {d.code: d.severity for d in v.diagnostics}
        assert codes.get("empty_result") == "info"
        assert not v.has_warnings or all(
            d.severity != "error" for d in v.diagnostics
        )

    def test_truncation_warning(self):
        v = verify_result(
            question="list artists", columns=["name"],
            rows=[["a"]], truncated=True,
        )
        assert any(d.code == "truncated_result" for d in v.diagnostics)

    def test_top_n_missing_order_limit(self):
        v = verify_result(
            question="top 5 customers by spending",
            columns=["name", "total"],
            rows=[["a", 1], ["b", 2]],
            generated_sql="SELECT name, total FROM customer",
        )
        assert any(d.code == "top_n_mismatch" for d in v.diagnostics)

    def test_top_n_satisfied(self):
        v = verify_result(
            question="top 5 customers by spending",
            columns=["name", "total"],
            rows=[["a", 1]],
            generated_sql="SELECT name, total FROM customer ORDER BY total DESC LIMIT 5",
        )
        assert not any(d.code == "top_n_mismatch" for d in v.diagnostics)

    def test_missing_aggregation(self):
        v = verify_result(
            question="how many invoices per customer",
            columns=["invoiceid"],
            rows=[[1], [2]],
            generated_sql="SELECT invoiceid FROM invoice",
        )
        assert any(d.code == "missing_aggregation" for d in v.diagnostics)

    def test_aggregation_present_ok(self):
        v = verify_result(
            question="total revenue",
            columns=["total"],
            rows=[[100]],
            generated_sql="SELECT SUM(total) AS total FROM invoice",
        )
        assert not any(d.code == "missing_aggregation" for d in v.diagnostics)

    def test_grain_mismatch_no_group_by(self):
        v = verify_result(
            question="revenue per country",
            columns=["total"],
            rows=[[100]],
            generated_sql="SELECT SUM(total) FROM invoice",
        )
        assert any(d.code == "grain_mismatch" for d in v.diagnostics)

    def test_grain_match_with_group_by(self):
        v = verify_result(
            question="revenue per country",
            columns=["country", "total"],
            rows=[["US", 100]],
            generated_sql="SELECT country, SUM(total) FROM invoice GROUP BY country",
        )
        assert not any(d.code == "grain_mismatch" for d in v.diagnostics)

    def test_irrelevant_columns_warning(self):
        v = verify_result(
            question="artist names",
            columns=["xyzzy", "frobnicate"],
            rows=[["a", "b"]],
            generated_sql="SELECT xyzzy, frobnicate FROM t",
        )
        assert any(d.code == "irrelevant_columns" for d in v.diagnostics)

    def test_relevant_columns_no_warning(self):
        v = verify_result(
            question="artist names",
            columns=["name"],
            rows=[["a"]],
            relevant_columns=["artist.name"],
        )
        assert not any(d.code == "irrelevant_columns" for d in v.diagnostics)

    def test_warnings_never_block(self):
        v = verify_result(
            question="top 3 albums",
            columns=["title"],
            rows=[["x"]],
            generated_sql="SELECT title FROM album",
        )
        assert v.has_warnings  # warns, but verification object itself is advisory
        assert all(d.severity in ("info", "warning") for d in v.diagnostics)


# ── Wave 3: ChartSpec & selection ─────────────────────────────────────────────


def _analytics(cols_rows):
    cols, rows = cols_rows
    return analyze_result(cols, rows)


class TestChartSelection:
    def test_kpi_single_row(self):
        a = _analytics((["total", "n"], [[100.0, 5]]))
        spec = select_chart_spec(a, question="total revenue", columns=["total", "n"], rows=[[100.0, 5]])
        assert spec.chart_type == ChartType.KPI
        assert validate_chart_spec(spec, ["total", "n"]) == []

    def test_bar_categorical_numeric(self):
        rows = [["US", 10], ["UK", 20], ["DE", 30]] * 3
        a = _analytics((["country", "revenue"], rows))
        spec = select_chart_spec(a, question="revenue by country", columns=["country", "revenue"], rows=rows)
        assert spec.chart_type == ChartType.BAR
        assert spec.x_axis.field == "country"
        assert spec.data[0]["country"] == "US"
        assert validate_chart_spec(spec, ["country", "revenue"]) == []

    def test_line_temporal(self):
        rows = [[f"2024-01-{i:02d}", i * 10] for i in range(1, 8)]
        a = _analytics((["dt", "amount"], rows))
        spec = select_chart_spec(a, question="revenue over time", columns=["dt", "amount"], rows=rows)
        assert spec.chart_type == ChartType.LINE
        assert spec.x_axis.type.value == "temporal"

    def test_pie_on_proportion_question(self):
        rows = [["rock", 50], ["pop", 30], ["jazz", 20]]
        a = _analytics((["genre", "share_pct"], rows))
        spec = select_chart_spec(
            a, question="percentage share by genre",
            columns=["genre", "share_pct"], rows=rows,
        )
        assert spec.chart_type in (ChartType.PIE, ChartType.DONUT)

    def test_donut_when_requested(self):
        rows = [["rock", 50], ["pop", 30], ["jazz", 20]]
        a = _analytics((["genre", "share_pct"], rows))
        spec = select_chart_spec(
            a, question="donut chart of genre share",
            columns=["genre", "share_pct"], rows=rows,
        )
        assert spec.chart_type == ChartType.DONUT

    def test_scatter_two_numerics(self):
        rows = [[float(i), float(i * 2)] for i in range(20)]
        cols = ["milliseconds", "unitprice"]
        a = _analytics((cols, rows))
        spec = select_chart_spec(a, question="price vs duration", columns=cols, rows=rows)
        assert spec.chart_type == ChartType.SCATTER

    def test_histogram_single_numeric(self):
        rows = [[float(i)] for i in range(40)]
        a = _analytics((["ms"], rows))
        spec = select_chart_spec(a, question="track length distribution", columns=["ms"], rows=rows)
        assert spec.chart_type == ChartType.HISTOGRAM

    def test_table_fallback_wide(self):
        cols = ["a", "b", "c", "d"]
        rows = [["x" * 50, "y" * 50, "z" * 50, "w" * 50] for _ in range(10)]
        a = _analytics((cols, rows))
        spec = select_chart_spec(a, question="details", columns=cols, rows=rows)
        assert spec.chart_type == ChartType.TABLE
        assert spec.fallback_reason

    def test_empty_result_table(self):
        a = _analytics((["a"], []))
        spec = select_chart_spec(a, question="q", columns=["a"], rows=[])
        assert spec.chart_type == ChartType.TABLE

    def test_spec_data_is_column_keyed(self):
        rows = [["US", 10], ["UK", 20]]
        a = _analytics((["country", "revenue"], rows))
        spec = select_chart_spec(a, question="revenue by country", columns=["country", "revenue"], rows=rows)
        assert spec.data == [
            {"country": "US", "revenue": 10},
            {"country": "UK", "revenue": 20},
        ]

    def test_spec_rejects_missing_fields(self):
        # model_validator raises on construction
        with pytest.raises(Exception):
            ChartSpec(
                chart_type=ChartType.BAR,
                title="t",
                x_axis={"field": "nope", "label": "Nope", "type": "category"},
                y_axis=[{"field": "alsono", "label": "X"}],
                data=[{"country": "US"}],
            )

    def test_validate_chart_spec_errors(self):
        bad = ChartSpec(
            chart_type=ChartType.PIE,
            title="t",
            x_axis={"field": "country", "label": "C", "type": "numeric"},
            y_axis=[{"field": "revenue", "label": "R"}],
            data=[{"country": "US", "revenue": 1}],
        )
        errors = validate_chart_spec(bad, ["country", "revenue"])
        assert errors  # pie requires categorical x


# ── Wave 3: graph integration ─────────────────────────────────────────────────


@pytest.fixture
def exec_mock(monkeypatch):
    mock = AsyncMock(
        return_value=QueryResult(
            sql="SELECT c.country, SUM(i.total) AS revenue FROM invoice i JOIN customer c ON i.customerid = c.customerid GROUP BY c.country",
            columns=["country", "revenue"],
            rows=[["US", 100.0], ["UK", 50.0], ["DE", 25.0]],
            row_count=3,
            truncated=False,
            execution_time_ms=1.0,
            sql_hash="h",
        )
    )
    monkeypatch.setattr("backend.src.graph.workflow.execute_query", mock)
    return mock


class TestGraphStage10:
    @pytest.mark.asyncio
    async def test_response_includes_stage10_fields(self, exec_mock):
        pipeline, _ = await _pipeline(
            lambda s, u: _json_sql(
                "SELECT c.country, SUM(i.total) AS revenue FROM invoice i JOIN customer c ON i.customerid = c.customerid GROUP BY c.country"
            )
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "revenue per country")

        assert response["status"] == "completed"
        assert response["analytics"]["column_count"] == 2
        assert response["analytics"]["columns"][1]["kind"] == "numeric"
        assert response["result_verification"] is not None
        assert response["chart_spec"]["chart_type"] in (
            "bar", "pie", "donut", "table"
        )
        assert response["chart_spec"]["data"]
        assert response["answer_summary"]

    @pytest.mark.asyncio
    async def test_verification_warnings_in_response(self, exec_mock):
        pipeline, _ = await _pipeline(
            # ORDER BY keeps the query semantically valid (Stage 14
            # missing_order_by gate); the absent LIMIT still triggers the
            # top_n_mismatch result-verification warning under test.
            lambda s, u: _json_sql("SELECT name FROM artist ORDER BY name")
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "5 highest revenue artists")

        # executed SQL lacks LIMIT → top_n warning expected
        codes = {
            d["code"]
            for d in response["result_verification"]["diagnostics"]
        }
        assert "top_n_mismatch" in codes
        assert "top_n_mismatch" in response["answer_summary"]

    @pytest.mark.asyncio
    async def test_empty_result_still_completes(self, monkeypatch):
        mock = AsyncMock(
            return_value=QueryResult(
                sql="SELECT name FROM artist WHERE 1=0",
                columns=["name"],
                rows=[],
                row_count=0,
                truncated=False,
                execution_time_ms=0.5,
                sql_hash="e",
            )
        )
        monkeypatch.setattr("backend.src.graph.workflow.execute_query", mock)
        pipeline, _ = await _pipeline(
            lambda s, u: _json_sql("SELECT name FROM artist WHERE 1=0")
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "artists in Antarctica")

        assert response["status"] == "completed"
        assert response["row_count"] == 0
        assert response["chart_spec"]["chart_type"] == "table"
        v_codes = {
            d["code"] for d in response["result_verification"]["diagnostics"]
        }
        assert "empty_result" in v_codes

    @pytest.mark.asyncio
    async def test_failed_status_has_no_stage10_payloads(self, exec_mock):
        pipeline, _ = await _pipeline(
            lambda s, u: _json_sql("DROP TABLE artist")
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "validation_failed"
        assert response["analytics"] is None
        assert response["chart_spec"] is None
        assert response["result_verification"] is None
