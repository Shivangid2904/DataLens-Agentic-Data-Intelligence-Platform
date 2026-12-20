"""
backend/tests/test_stage14_issue_fixes.py
Regression tests for the five screenshot-reported DataLens issues:

  1. System-health indicator consistency (readiness probes real Postgres).
  2. False `non_contributing_join` warning on single-table COUNT(*).
  3. GROUP BY / ranking mis-analysis for "longest tracks" style questions.
  4. Temporal-series questions ("change by decade") imply COUNT+GROUP+ORDER.
  5. Unused organization_mri-style joins escalated to a correctable error.

Offline tests: mocked LLM / patched probes — no Ollama, no live Postgres.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.src.agents.text_to_sql.question_understanding import (
    SchemaAwareQuestionAnalyzer,
)
from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    RelevantTable,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.semantic_verifier import verify_semantic_sql
from backend.src.db.config import PostgresConfig
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    TableSchema,
)


# ── Shared fixtures ───────────────────────────────────────────────────────────


def _col(name: str, dtype: str = "text") -> ColumnInfo:
    return ColumnInfo(name=name, data_type=dtype, is_nullable=True)


def _tbl(name, cols, pks, fks):
    return TableSchema(
        table_name=name,
        columns=[_col(c) for c in cols],
        primary_keys=pks,
        foreign_keys=[
            ForeignKey(column=a, referenced_table=b, referenced_column=c)
            for a, b, c in fks
        ],
    )


def _orbitiq_schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="orbitiq",
        tables=[
            _tbl(
                "missions",
                ["mission_id", "organization_id", "launch_site_id",
                 "launch_decade", "launch_year", "is_success", "cost_usd_millions"],
                ["mission_id"],
                [("organization_id", "organizations", "organization_id"),
                 ("launch_site_id", "launch_sites", "launch_site_id")],
            ),
            _tbl("organizations", ["organization_id", "name"], ["organization_id"], []),
            _tbl(
                "organization_mri",
                ["organization_id", "mri", "total_launches", "success_rate"],
                ["organization_id"],
                [("organization_id", "organizations", "organization_id")],
            ),
            _tbl("launch_sites", ["launch_site_id", "name", "country"],
                 ["launch_site_id"], []),
        ],
    )


def _chinook_schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="datalens",
        tables=[
            _tbl("track", ["trackid", "name", "milliseconds", "genreid"],
                 ["trackid"], [("genreid", "genre", "genreid")]),
            _tbl("genre", ["genreid", "name"], ["genreid"], []),
            _tbl(
                "invoiceline",
                ["invoicelineid", "invoiceid", "trackid", "unitprice", "quantity"],
                ["invoicelineid"],
                [("invoiceid", "invoice", "invoiceid"),
                 ("trackid", "track", "trackid")],
            ),
            _tbl("invoice", ["invoiceid", "customerid", "total"],
                 ["invoiceid"], [("customerid", "customer", "customerid")]),
            _tbl("customer", ["customerid", "firstname", "lastname"],
                 ["customerid"], []),
        ],
    )


def _understanding(question: str, tables, schema=None) -> QuestionUnderstandingResult:
    return QuestionUnderstandingResult(
        question=question,
        relevant_tables=[
            RelevantTable(table_name=t, score=1.0, reason="test") for t in tables
        ],
        support_status=SchemaSupportStatus.SUPPORTED,
        reasoning_summary="test",
    )


def _verify(sql: str, question: str, schema, tables):
    return verify_semantic_sql(
        sql,
        understanding=_understanding(question, tables),
        question=question,
        schema=schema,
    )


# ── Issue 2: unused-join warning only for genuine JOINs ───────────────────────


class TestUnusedJoinWarning:
    SCHEMA = _chinook_schema()
    TABLES = ["track", "invoiceline", "genre", "invoice", "customer"]

    def test_count_star_single_table_no_warning(self):
        diags = _verify(
            "SELECT COUNT(*) FROM invoiceline",
            "How many invoice lines are there?",
            self.SCHEMA,
            self.TABLES,
        )
        assert not [d for d in diags if d.code == "non_contributing_join"]

    def test_count_star_with_unused_join_warns(self):
        diags = _verify(
            "SELECT COUNT(*) FROM track t "
            "JOIN invoiceline il ON t.trackid = il.trackid",
            "How many tracks are there?",
            self.SCHEMA,
            self.TABLES,
        )
        warnings = [d for d in diags if d.code == "non_contributing_join"]
        assert any("invoiceline" in d.tables[0] for d in warnings)

    def test_legitimate_join_no_warning(self):
        diags = _verify(
            "SELECT g.name, COUNT(t.trackid) FROM track t "
            "JOIN genre g ON g.genreid = t.genreid GROUP BY g.name",
            "tracks per genre",
            self.SCHEMA,
            self.TABLES,
        )
        assert not [d for d in diags if d.code == "non_contributing_join"]

    def test_aliased_unused_join_warns(self):
        diags = _verify(
            "SELECT t.name FROM track t "
            "JOIN invoiceline il ON t.trackid = il.trackid",
            "list track names",
            self.SCHEMA,
            self.TABLES,
        )
        warnings = [d for d in diags if d.code == "non_contributing_join"]
        assert any("invoiceline" in d.tables[0] for d in warnings)

    def test_cte_reference_is_not_a_physical_join_warning(self):
        # A CTE name used as a join target must not be reported as a
        # physical table join.
        sql = (
            "WITH top_tracks AS (SELECT trackid, name FROM track) "
            "SELECT tt.name, g.name FROM top_tracks tt "
            "JOIN track t ON t.trackid = tt.trackid "
            "JOIN genre g ON g.genreid = t.genreid"
        )
        diags = _verify(sql, "track genre names", self.SCHEMA, self.TABLES)
        assert not [
            d for d in diags
            if d.code == "non_contributing_join" and "top_tracks" in d.tables
        ]

    def test_subquery_join_source_not_flagged_as_table(self):
        sql = (
            "SELECT t.name FROM track t "
            "JOIN (SELECT trackid FROM invoiceline) il ON t.trackid = il.trackid"
        )
        diags = _verify(sql, "track names", self.SCHEMA, self.TABLES)
        # The derived table has no physical name — nothing to warn about.
        assert not [
            d for d in diags
            if d.code == "non_contributing_join" and "il" in d.tables
        ]


# ── Issue 5: unused metric-table join becomes a correctable error ──────────────


class TestUnusedMetricJoin:
    SCHEMA = _orbitiq_schema()
    TABLES = ["missions", "organizations", "organization_mri", "launch_sites"]

    def test_mri_join_for_mission_count_is_error(self):
        sql = (
            "SELECT o.name, COUNT(m.mission_id) AS num_missions "
            "FROM missions m "
            "JOIN organizations o ON m.organization_id = o.organization_id "
            "JOIN organization_mri om ON o.organization_id = om.organization_id "
            "GROUP BY o.name ORDER BY num_missions DESC LIMIT 1"
        )
        diags = _verify(
            sql,
            "Which organization has launched the most missions?",
            self.SCHEMA,
            self.TABLES,
        )
        errors = [
            d for d in diags
            if d.severity == "error" and d.code == "grain_multiplying_join"
        ]
        assert errors
        assert any("organization_mri" in d.tables for d in errors)

    def test_clean_mission_ranking_has_no_join_error(self):
        sql = (
            "SELECT o.name, COUNT(m.mission_id) AS num_missions "
            "FROM missions m "
            "JOIN organizations o ON m.organization_id = o.organization_id "
            "GROUP BY o.name ORDER BY num_missions DESC LIMIT 1"
        )
        diags = _verify(
            sql,
            "Which organization has launched the most missions?",
            self.SCHEMA,
            self.TABLES,
        )
        assert not [d for d in diags if d.severity == "error"]

    def test_legitimate_mri_query_not_flagged(self):
        sql = (
            "SELECT organization_name, mri FROM organization_mri "
            "ORDER BY mri DESC LIMIT 10"
        )
        # organization_mri.organization_name is not in this minimal schema;
        # use o.name via join instead.
        sql = (
            "SELECT o.name, om.mri FROM organization_mri om "
            "JOIN organizations o ON om.organization_id = o.organization_id "
            "ORDER BY om.mri DESC LIMIT 10"
        )
        diags = _verify(
            sql,
            "Which organization has the highest MRI?",
            self.SCHEMA,
            self.TABLES,
        )
        assert not [d for d in diags if d.severity == "error"]


# ── Issue 3: ungrouped projected columns ──────────────────────────────────────


class TestUngroupedColumn:
    SCHEMA = _chinook_schema()
    TABLES = ["track", "invoiceline", "genre", "invoice", "customer"]

    def test_longest_tracks_bad_group_by_flagged(self):
        sql = (
            "SELECT t.name, t.milliseconds FROM track t "
            "JOIN invoiceline il ON t.trackid = il.trackid "
            "GROUP BY t.name ORDER BY MAX(t.milliseconds) DESC LIMIT 10"
        )
        diags = _verify(sql, "List the longest tracks", self.SCHEMA, self.TABLES)
        errors = [d for d in diags if d.code == "ungrouped_column"]
        assert errors
        assert "milliseconds" in errors[0].message

    def test_expected_longest_tracks_sql_clean(self):
        sql = (
            "SELECT name, milliseconds FROM track "
            "ORDER BY milliseconds DESC LIMIT 10"
        )
        diags = _verify(sql, "List the longest tracks", self.SCHEMA, ["track"])
        assert not [d for d in diags if d.severity == "error"]

    def test_grouped_pk_functional_dependency_allowed(self):
        # GROUP BY the PK lets Postgres project other columns of that table.
        sql = (
            "SELECT c.customerid, c.firstname, SUM(i.total) AS spend "
            "FROM customer c JOIN invoice i ON c.customerid = i.customerid "
            "GROUP BY c.customerid ORDER BY spend DESC"
        )
        diags = _verify(
            sql, "top customers by spend", self.SCHEMA,
            ["customer", "invoice"],
        )
        assert not [d for d in diags if d.code == "ungrouped_column"]

    def test_aggregated_column_not_flagged(self):
        sql = (
            "SELECT g.name, MAX(t.milliseconds) AS longest "
            "FROM track t JOIN genre g ON g.genreid = t.genreid "
            "GROUP BY g.name"
        )
        diags = _verify(sql, "longest track per genre", self.SCHEMA,
                        ["track", "genre"])
        assert not [d for d in diags if d.code == "ungrouped_column"]

    def test_ordinal_group_by_covered(self):
        sql = (
            "SELECT g.name, COUNT(t.trackid) AS c FROM track t "
            "JOIN genre g ON g.genreid = t.genreid GROUP BY 1"
        )
        diags = _verify(sql, "tracks per genre", self.SCHEMA, ["track", "genre"])
        assert not [d for d in diags if d.code == "ungrouped_column"]

    def test_cte_sourced_columns_not_flagged(self):
        # Columns from a CTE cannot be resolved to physical tables — the
        # checker must stay silent rather than false-positive.
        sql = (
            "WITH agg AS (SELECT genreid, COUNT(*) AS c FROM track GROUP BY genreid) "
            "SELECT a.c, g.name FROM agg a JOIN genre g ON g.genreid = a.genreid"
        )
        diags = _verify(sql, "genre counts", self.SCHEMA, ["track", "genre"])
        assert not [d for d in diags if d.code == "ungrouped_column"]


# ── Issue 3 (cont.): extreme-value subquery on ranked-list questions ───────────


class TestExtremeValueSubquery:
    SCHEMA = _chinook_schema()
    TABLES = ["track", "invoiceline", "genre", "invoice", "customer"]

    def test_longest_tracks_max_subquery_flagged(self):
        sql = (
            "SELECT track.name, track.milliseconds FROM track "
            "WHERE milliseconds = (SELECT MAX(milliseconds) FROM track) "
            "ORDER BY milliseconds DESC LIMIT 10"
        )
        diags = _verify(sql, "List the longest tracks", self.SCHEMA, ["track"])
        errors = [d for d in diags if d.code == "extreme_value_subquery"]
        assert errors
        assert errors[0].severity == "error"

    def test_shortest_tracks_min_subquery_flagged(self):
        sql = (
            "SELECT track.name, track.milliseconds FROM track "
            "WHERE milliseconds = (SELECT MIN(milliseconds) FROM track) "
            "ORDER BY track.milliseconds LIMIT 10"
        )
        diags = _verify(sql, "List the shortest tracks", self.SCHEMA, ["track"])
        assert [d for d in diags if d.code == "extreme_value_subquery"]

    def test_order_by_limit_version_clean(self):
        sql = (
            "SELECT name, milliseconds FROM track "
            "ORDER BY milliseconds DESC LIMIT 10"
        )
        diags = _verify(sql, "List the longest tracks", self.SCHEMA, ["track"])
        assert not [d for d in diags if d.code == "extreme_value_subquery"]

    def test_single_value_question_not_flagged(self):
        # "What is the longest track" is not list phrasing; an equality
        # subquery is a legitimate answer shape there.
        sql = (
            "SELECT name, milliseconds FROM track "
            "WHERE milliseconds = (SELECT MAX(milliseconds) FROM track)"
        )
        diags = _verify(
            sql, "What is the longest track?", self.SCHEMA, ["track"]
        )
        assert not [d for d in diags if d.code == "extreme_value_subquery"]

    def test_max_subquery_on_non_ranking_question_not_flagged(self):
        sql = (
            "SELECT name FROM track "
            "WHERE milliseconds = (SELECT MAX(milliseconds) FROM track)"
        )
        diags = _verify(
            sql, "Show tracks matching the maximum duration", self.SCHEMA,
            ["track"],
        )
        assert not [d for d in diags if d.code == "extreme_value_subquery"]


# ── Issue 4 (cont.): missing ORDER BY when ordering was requested ──────────────


class TestMissingOrderBy:
    SCHEMA = _orbitiq_schema()
    TABLES = ["missions", "organizations", "organization_mri", "launch_sites"]

    def _verify_with_ops(self, sql, question, order_by):
        from backend.src.agents.text_to_sql.schemas import RequiredOperations

        understanding = _understanding(question, self.TABLES)
        understanding.required_operations = RequiredOperations(order_by=order_by)
        return verify_semantic_sql(
            sql, understanding=understanding, question=question,
            schema=self.SCHEMA,
        )

    def test_decade_series_without_order_by_flagged(self):
        sql = (
            "SELECT launch_decade, COUNT(*) AS c FROM missions "
            "GROUP BY launch_decade"
        )
        diags = self._verify_with_ops(
            sql, "How did launch activity change by decade?", order_by=True
        )
        errors = [d for d in diags if d.code == "missing_order_by"]
        assert errors
        assert errors[0].severity == "error"

    def test_decade_series_with_order_by_clean(self):
        sql = (
            "SELECT launch_decade, COUNT(*) AS c FROM missions "
            "GROUP BY launch_decade ORDER BY launch_decade"
        )
        diags = self._verify_with_ops(
            sql, "How did launch activity change by decade?", order_by=True
        )
        assert not [d for d in diags if d.code == "missing_order_by"]

    def test_unordered_question_not_flagged(self):
        sql = "SELECT COUNT(*) FROM missions"
        diags = self._verify_with_ops(
            sql, "How many missions are recorded?", order_by=False
        )
        assert not [d for d in diags if d.code == "missing_order_by"]


# ── Nested aggregates (PostgreSQL rejects AVG(COUNT(*))) ──────────────────────


class TestNestedAggregate:
    SCHEMA = _orbitiq_schema()
    TABLES = ["missions", "organizations"]

    def test_avg_of_count_flagged(self):
        sql = (
            "SELECT launch_decade, COUNT(*) AS c, "
            "AVG(COUNT(*)::numeric / 1000000.0) AS score "
            "FROM missions GROUP BY launch_decade ORDER BY launch_decade"
        )
        diags = _verify(
            sql, "launch activity by decade", self.SCHEMA, self.TABLES
        )
        errors = [d for d in diags if d.code == "nested_aggregate"]
        assert errors
        assert errors[0].severity == "error"

    def test_simple_aggregates_clean(self):
        sql = (
            "SELECT launch_decade, COUNT(*) AS c, AVG(cost_usd_millions) AS a "
            "FROM missions GROUP BY launch_decade ORDER BY launch_decade"
        )
        diags = _verify(
            sql, "launch activity by decade", self.SCHEMA, self.TABLES
        )
        assert not [d for d in diags if d.code == "nested_aggregate"]

    # ── Scope boundaries: aggregates in independent query levels are legal.
    # All "valid" cases below were confirmed against live PostgreSQL 16.

    def test_aggregate_over_scalar_subquery_aggregate_clean(self):
        # SUM((SELECT COUNT(*) ...)) — the inner COUNT belongs to a
        # separate query scope; PostgreSQL accepts this.
        sql = "SELECT SUM((SELECT COUNT(*) FROM missions)) FROM missions"
        diags = _verify(sql, "total", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_aggregate_over_case_with_subquery_clean(self):
        # AVG(CASE WHEN x > (SELECT MAX(y) ...) ...) — subquery aggregate
        # is a separate query level inside a CASE argument.
        sql = (
            "SELECT AVG(CASE WHEN cost_usd_millions > "
            "(SELECT MAX(cost_usd_millions) FROM missions) "
            "THEN 1 ELSE 0 END) FROM missions"
        )
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_cte_based_aggregation_clean(self):
        # Aggregate inside a CTE consumed by an outer aggregate — the
        # canonical "compute inner value in a CTE first" pattern.
        sql = (
            "WITH a AS (SELECT launch_decade, COUNT(*) AS c "
            "FROM missions GROUP BY launch_decade) "
            "SELECT SUM(c) FROM a"
        )
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_derived_table_aggregate_clean(self):
        sql = "SELECT SUM(s.c) FROM (SELECT COUNT(*) AS c FROM missions) s"
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_window_function_clean(self):
        sql = (
            "SELECT launch_decade, "
            "COUNT(*) OVER (PARTITION BY launch_decade) AS c FROM missions"
        )
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_independent_aggregate_expressions_clean(self):
        sql = "SELECT COUNT(*), AVG(cost_usd_millions) FROM missions"
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        assert not [d for d in diags if d.code == "nested_aggregate"]

    def test_deep_same_scope_nesting_still_flagged(self):
        # SUM(AVG(COUNT(*))) — all three aggregates share one query level.
        sql = "SELECT SUM(AVG(COUNT(*))) FROM missions"
        diags = _verify(sql, "q", self.SCHEMA, self.TABLES)
        errors = [d for d in diags if d.code == "nested_aggregate"]
        assert errors
        assert errors[0].severity == "error"


# ── BM25 lexical priming for hybrid retrieval (Stage 15 gap fix) ─────────────


class TestBM25Priming:
    """_prime_bm25 loads the dataset corpus into the retriever's lexical
    index so hybrid_pgvector_bge genuinely fuses BM25 + dense signals."""

    def test_prime_populates_lexical_index(self):
        from types import SimpleNamespace

        from backend.src.mcp_servers.context import _prime_bm25
        from backend.src.rag.bm25_retriever import BM25Retriever

        retriever = SimpleNamespace(bm25=BM25Retriever([]))
        _prime_bm25(retriever, "chinook")
        assert len(retriever.bm25.chunks) == 43
        assert retriever.bm25.chunk_ids()

    def test_prime_populates_orbitiq_corpus(self):
        from types import SimpleNamespace

        from backend.src.mcp_servers.context import _prime_bm25
        from backend.src.rag.bm25_retriever import BM25Retriever

        retriever = SimpleNamespace(bm25=BM25Retriever([]))
        _prime_bm25(retriever, "orbitiq")
        assert len(retriever.bm25.chunks) == 29

    def test_prime_without_bm25_is_noop(self):
        from types import SimpleNamespace

        from backend.src.mcp_servers.context import _prime_bm25

        _prime_bm25(SimpleNamespace(bm25=None), "chinook")  # must not raise
        _prime_bm25(SimpleNamespace(), "chinook")  # no attribute at all

    def test_prime_corpus_failure_keeps_empty_index(self, monkeypatch):
        from types import SimpleNamespace

        from backend.src.mcp_servers.context import _prime_bm25
        from backend.src.rag import corpus as corpus_mod
        from backend.src.rag.bm25_retriever import BM25Retriever

        def _boom(key):
            raise FileNotFoundError("corpus missing")

        monkeypatch.setattr(corpus_mod.Corpus, "load_dataset", staticmethod(_boom))
        retriever = SimpleNamespace(bm25=BM25Retriever([]))
        _prime_bm25(retriever, "chinook")  # must not raise
        assert retriever.bm25.chunks == []


# ── Validator: CASE WHEN is an expression, not a function call ────────────────


class TestCaseExpressionValidation:
    def test_case_when_passes_function_check(self):
        from backend.src.db.sql_validator import SQLValidator

        validator = SQLValidator(
            known_tables={"missions"},
            known_columns={
                "missions": {"mission_id", "is_success", "launch_decade"}
            },
        )
        sql = (
            "SELECT launch_decade, COUNT(*) AS total, "
            "COUNT(CASE WHEN is_success = 1 THEN 1 END) AS ok "
            "FROM missions GROUP BY launch_decade"
        )
        result = validator.validate(sql)
        assert result is not None  # no DangerousFunctionError raised


# ── Issues 3 & 4: analyzer operation detection ────────────────────────────────


class TestAnalyzerOperations:
    def _analyzer(self, schema):
        return SchemaAwareQuestionAnalyzer(schema)

    @pytest.mark.asyncio
    async def test_longest_tracks_is_ranking_not_grouping(self):
        res = await self._analyzer(_chinook_schema()).analyze(
            "List the longest tracks"
        )
        ops = res.required_operations
        assert ops.order_by is True
        assert ops.group_by is False
        assert ops.aggregation is False

    @pytest.mark.asyncio
    async def test_shortest_tracks_is_ranking_not_grouping(self):
        res = await self._analyzer(_chinook_schema()).analyze(
            "List the shortest tracks"
        )
        ops = res.required_operations
        assert ops.order_by is True
        assert ops.group_by is False
        assert ops.aggregation is False

    @pytest.mark.asyncio
    async def test_decade_change_implies_count_group_order(self):
        res = await self._analyzer(_orbitiq_schema()).analyze(
            "How did launch activity change by decade?"
        )
        ops = res.required_operations
        assert ops.aggregation is True
        assert "COUNT" in ops.aggregation_functions
        assert ops.group_by is True
        assert ops.order_by is True

    @pytest.mark.asyncio
    async def test_per_year_implies_group_order(self):
        res = await self._analyzer(_orbitiq_schema()).analyze(
            "How many missions per year?"
        )
        ops = res.required_operations
        assert ops.group_by is True
        assert ops.order_by is True

    @pytest.mark.asyncio
    async def test_most_missions_still_groups(self):
        res = await self._analyzer(_orbitiq_schema()).analyze(
            "Which organization has launched the most missions?"
        )
        ops = res.required_operations
        assert ops.aggregation is True
        assert ops.group_by is True
        assert ops.order_by is True

    @pytest.mark.asyncio
    async def test_revenue_by_country_unchanged(self):
        res = await self._analyzer(_chinook_schema()).analyze(
            "Show total revenue by country"
        )
        ops = res.required_operations
        assert "SUM" in ops.aggregation_functions
        assert ops.group_by is True


# ── Issue 1: readiness probes real Postgres datasets ──────────────────────────


def _pg_cfg(db: str) -> PostgresConfig:
    return PostgresConfig(
        admin_dsn=f"postgresql+asyncpg://u:p@localhost:5432/{db}",
        reader_dsn=f"postgresql+asyncpg://r:p@localhost:5432/{db}",
        pool_size=1,
        pool_recycle=60,
        query_timeout_seconds=5,
        max_result_rows=10,
        strict_mode=False,
        schema_cache_ttl=60,
    )


class TestReadinessPostgres:
    def _app_with_pg(self, monkeypatch, probe_result):
        from backend.src.api import main as main_mod

        app = main_mod.create_app()
        app.state.pg_configs = {
            "chinook": _pg_cfg("datalens"),
            "orbitiq": _pg_cfg("orbitiq"),
        }

        async def fake_probe(cfg):
            return dict(probe_result)

        monkeypatch.setattr(main_mod, "probe_admin_connection", fake_probe)
        # Keep the Ollama probe deterministic.
        import httpx
        from unittest.mock import AsyncMock, patch

        resp = httpx.Response(
            status_code=200,
            json={"models": [{"name": "llama3.2:latest"}]},
            request=httpx.Request("GET", "http://x/api/tags"),
        )
        return app, patch(
            "httpx.AsyncClient.get", new_callable=AsyncMock, return_value=resp
        )

    def test_readiness_reports_postgres_datasets(self, monkeypatch):
        app, ollama_patch = self._app_with_pg(
            monkeypatch,
            {"connected": True, "version": "PG 16", "in_recovery": False,
             "error": None},
        )
        client = TestClient(app)
        with ollama_patch:
            resp = client.get("/api/readiness")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        db = data["components"]["database"]
        assert db["status"] == "connected"
        assert set(db["details"]["datasets"]) == {"chinook", "orbitiq"}
        # Legacy SQLite file demoted to informational component.
        assert "papers_db" in data["components"]

    def test_readiness_postgres_down_is_unready(self, monkeypatch):
        app, ollama_patch = self._app_with_pg(
            monkeypatch,
            {"connected": False, "version": None, "in_recovery": None,
             "error": "connection refused"},
        )
        client = TestClient(app)
        with ollama_patch:
            resp = client.get("/api/readiness")
        assert resp.status_code == 503
        data = resp.json()
        assert data["status"] == "unready"
        assert data["components"]["database"]["status"] == "unavailable"

    def test_readiness_partial_outage_names_dataset(self, monkeypatch):
        from backend.src.api import main as main_mod

        app = main_mod.create_app()
        app.state.pg_configs = {
            "chinook": _pg_cfg("datalens"),
            "orbitiq": _pg_cfg("orbitiq"),
        }

        async def fake_probe(cfg):
            if cfg.admin_dsn.endswith("/orbitiq"):
                return {"connected": False, "version": None,
                        "in_recovery": None, "error": "down"}
            return {"connected": True, "version": "PG 16",
                    "in_recovery": False, "error": None}

        monkeypatch.setattr(main_mod, "probe_admin_connection", fake_probe)

        import httpx
        from unittest.mock import AsyncMock, patch

        resp = httpx.Response(
            status_code=200,
            json={"models": [{"name": "llama3.2:latest"}]},
            request=httpx.Request("GET", "http://x/api/tags"),
        )
        client = TestClient(app)
        with patch("httpx.AsyncClient.get", new_callable=AsyncMock,
                   return_value=resp):
            r = client.get("/api/readiness")
        assert r.status_code == 503
        db = r.json()["components"]["database"]
        assert db["status"] == "unavailable"
        assert "orbitiq" in db["message"]
        assert db["details"]["datasets"]["chinook"]["connected"] is True
        assert db["details"]["datasets"]["orbitiq"]["connected"] is False
