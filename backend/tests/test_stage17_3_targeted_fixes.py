"""
backend/tests/test_stage17_3_targeted_fixes.py
DataLens Stage 17.3 targeted fixes — offline unit tests.

Covers the five approved fixes from docs/STAGE17_3_TARGETED_DIAGNOSTICS.md:

  1. Temporal-series detection: "during the year 2011" is a filter, not a
     trend; scalar aggregates must not require ORDER BY.
  2. Column/measure disambiguation: catalogue `track.unitprice` preferred
     over `invoiceline.unitprice`; mission-level success rate computed
     from `missions.is_success`, not `organization_mri` score columns.
  3. Evidence hygiene: retrieved SQL examples cannot inject unsupported
     date predicates, literals, WHERE clauses, or LIMIT values.
  4. Distinct-entity semantics: "which site and country was used" returns
     distinct tuples (DISTINCT/GROUP BY), not per-record rows.
  5. Operation detection: comparative filters ("more than") and
     rate/ratio measures ("success rate") set WHERE/AVG correctly.

All tests run offline — no LLM, no database, no Docker.
"""

from __future__ import annotations

import pytest

from backend.src.agents.text_to_sql.evidence_context import (
    filter_evidence_for_question,
)
from backend.src.agents.text_to_sql.question_understanding import (
    SchemaAwareQuestionAnalyzer,
)
from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    RelevantTable,
    RequiredOperations,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.schema_context import build_schema_context
from backend.src.agents.text_to_sql.semantic_verifier import verify_semantic_sql
from backend.src.datasets import ORBITIQ_PROFILE
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    TableSchema,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _col(name: str, dtype: str = "text") -> ColumnInfo:
    return ColumnInfo(name=name, data_type=dtype, is_nullable=True)


def _tbl(name, cols, pks, fks):
    return TableSchema(
        table_name=name,
        columns=[_col(c, "numeric" if c in {"unitprice", "total", "is_success", "success_rate", "mri"} else "text") for c in cols],
        primary_keys=pks,
        foreign_keys=[
            ForeignKey(column=a, referenced_table=b, referenced_column=c)
            for a, b, c in fks
        ],
    )


def _chinook_schema() -> DatabaseSchema:
    """Chinook subset where both track and invoiceline expose unitprice."""
    return DatabaseSchema(
        database="datalens",
        tables=[
            _tbl(
                "track",
                ["trackid", "name", "albumid", "milliseconds", "unitprice"],
                ["trackid"],
                [("albumid", "album", "albumid")],
            ),
            _tbl("album", ["albumid", "title", "artistid"], ["albumid"], []),
            _tbl(
                "invoiceline",
                ["invoicelineid", "invoiceid", "trackid", "unitprice", "quantity"],
                ["invoicelineid"],
                [("invoiceid", "invoice", "invoiceid"),
                 ("trackid", "track", "trackid")],
            ),
            _tbl(
                "invoice",
                ["invoiceid", "customerid", "invoicedate", "total"],
                ["invoiceid"],
                [("customerid", "customer", "customerid")],
            ),
            _tbl(
                "customer",
                ["customerid", "firstname", "lastname", "country"],
                ["customerid"],
                [],
            ),
        ],
    )


def _orbitiq_schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="orbitiq",
        tables=[
            _tbl(
                "missions",
                ["mission_id", "organization_id", "launch_site_id",
                 "launch_decade", "launch_year", "is_success",
                 "cost_usd_millions", "mission_status"],
                ["mission_id"],
                [("organization_id", "organizations", "organization_id"),
                 ("launch_site_id", "launch_sites", "launch_site_id")],
            ),
            _tbl("organizations", ["organization_id", "name"],
                 ["organization_id"], []),
            _tbl(
                "organization_mri",
                ["organization_id", "organization_name", "total_launches",
                 "successful_launches", "failed_launches", "success_rate",
                 "launch_volume_score", "mri"],
                ["organization_id"],
                [("organization_id", "organizations", "organization_id")],
            ),
            _tbl("launch_sites", ["launch_site_id", "name", "country"],
                 ["launch_site_id"], []),
        ],
    )


def _orbitiq_analyzer() -> SchemaAwareQuestionAnalyzer:
    return SchemaAwareQuestionAnalyzer(
        _orbitiq_schema(),
        metric_synonyms=ORBITIQ_PROFILE.metric_synonyms,
        concrete_disambiguators=ORBITIQ_PROFILE.concrete_disambiguators,
    )


def _understanding(question: str, tables, ops=None) -> QuestionUnderstandingResult:
    return QuestionUnderstandingResult(
        question=question,
        relevant_tables=[
            RelevantTable(table_name=t, score=1.0, reason="test") for t in tables
        ],
        required_operations=ops or RequiredOperations(),
        support_status=SchemaSupportStatus.SUPPORTED,
        reasoning_summary="test",
    )


# ── Fix 1: temporal-series detection ─────────────────────────────────────────


class TestTemporalSeriesDetection:
    @pytest.mark.asyncio
    async def test_single_year_is_filter_not_series(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        res = await analyzer.analyze(
            "How many invoices were issued during the year 2011?"
        )
        ops = res.required_operations
        assert ops.where is True
        assert ops.aggregation is True
        assert "COUNT" in ops.aggregation_functions
        # A scalar COUNT over a filtered period needs no ordering/grouping.
        assert ops.order_by is False
        assert ops.group_by is False

    @pytest.mark.asyncio
    async def test_single_year_range_is_filter_not_series(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        res = await analyzer.analyze(
            "How many invoices were issued from 2015-2020?"
        )
        ops = res.required_operations
        assert ops.order_by is False
        assert ops.group_by is False

    @pytest.mark.asyncio
    async def test_multi_period_trend_still_series(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        res = await analyzer.analyze(
            "How did invoice volume change by year?"
        )
        ops = res.required_operations
        assert ops.order_by is True
        assert ops.group_by is True
        assert ops.aggregation is True

    @pytest.mark.asyncio
    async def test_per_year_still_series(self):
        analyzer = _orbitiq_analyzer()
        res = await analyzer.analyze("How many missions per year?")
        ops = res.required_operations
        assert ops.group_by is True
        assert ops.order_by is True

    def test_scalar_count_without_order_by_not_flagged(self):
        """The tf-date-01 failure mode: missing_order_by on scalar COUNT."""
        sql = (
            "SELECT COUNT(*) AS num_invoices FROM invoice "
            "WHERE EXTRACT(YEAR FROM invoicedate) = 2011"
        )
        understanding = _understanding(
            "How many invoices were issued during the year 2011?",
            ["invoice"],
            ops=RequiredOperations(where=True, aggregation=True),
        )
        diags = verify_semantic_sql(
            sql,
            understanding=understanding,
            question=understanding.question,
            schema=_chinook_schema(),
        )
        assert not [d for d in diags if d.code == "missing_order_by"]


# ── Fix 2 + 5: column/measure disambiguation & operation detection ────────────


class TestColumnAndMeasureDisambiguation:
    @pytest.mark.asyncio
    async def test_track_price_prefers_catalogue_over_line_items(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        res = await analyzer.analyze("How many tracks cost more than 1.00?")
        context_tables = {t.table_name for t in res.relevant_tables}
        prompt_tables = set(res.context_tables)
        assert "track" in context_tables
        assert "track" in prompt_tables
        # invoiceline may remain a relevant table for join discovery, but
        # its columns must not reach the generation prompt unchallenged.
        assert "invoiceline" not in prompt_tables
        # Comparative filter detection (fix 5).
        assert res.required_operations.where is True
        assert res.required_operations.aggregation is True

    @pytest.mark.asyncio
    async def test_track_unitprice_selected_as_relevant_column(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        res = await analyzer.analyze("How many tracks cost more than 1.00?")
        col_names = {
            (c.table_name, c.column_name) for c in res.relevant_columns
        }
        assert ("track", "unitprice") in col_names

    @pytest.mark.asyncio
    async def test_mission_success_rate_uses_avg_and_hides_org_mri(self):
        analyzer = _orbitiq_analyzer()
        res = await analyzer.analyze(
            "How has the mission success rate trended by decade, "
            "and which decade performed best?"
        )
        ops = res.required_operations
        assert ops.aggregation is True
        assert "AVG" in ops.aggregation_functions
        assert ops.group_by is True
        assert ops.order_by is True
        prompt_tables = set(res.context_tables)
        assert "missions" in prompt_tables
        # organization-level pre-aggregated metrics must not be exposed
        # for a missions-only rate question.
        assert "organization_mri" not in prompt_tables

    @pytest.mark.asyncio
    async def test_comparative_filters_detected(self):
        analyzer = SchemaAwareQuestionAnalyzer(_chinook_schema())
        for question in (
            "How many tracks cost more than 1.00?",
            "Which albums have at least 10 tracks?",
            "Show invoices with total greater than 20",
        ):
            res = await analyzer.analyze(question)
            assert res.required_operations.where is True, question

    @pytest.mark.asyncio
    async def test_rate_measure_detected(self):
        analyzer = _orbitiq_analyzer()
        res = await analyzer.analyze(
            "What is the mission success rate by decade?"
        )
        assert "AVG" in res.required_operations.aggregation_functions
        assert "rate/ratio" in res.detected_metrics


# ── Fix 3: evidence hygiene ──────────────────────────────────────────────────


def _example_item(sql: str, *, rank: int = 1, doc_id: str = "ex") -> dict:
    return {
        "rank": rank,
        "doc_id": doc_id,
        "doc_type": "sql_example",
        "source": "nl_to_sql_examples.json",
        "content": (
            "Question: example question\n"
            f"SQL: {sql}\n"
            "Tables: invoice\n"
            "Notes: test"
        ),
    }


class TestEvidenceHygiene:
    ALL_TIME_Q = (
        "Which customers have spent the most? Show the customer name "
        "and total invoice amount for the top 5 customers."
    )

    def test_year_predicate_example_dropped_for_all_time_question(self):
        item = _example_item(
            "SELECT c.firstname, SUM(i.total) FROM invoice i "
            "JOIN customer c ON i.customerid = c.customerid "
            "WHERE i.invoicedate >= '2013-01-01' "
            "AND i.invoicedate < '2014-01-01' "
            "GROUP BY c.customerid ORDER BY SUM(i.total) DESC LIMIT 10"
        )
        kept = filter_evidence_for_question([item], self.ALL_TIME_Q)
        assert kept == []

    def test_year_predicate_example_kept_when_question_has_year(self):
        item = _example_item(
            "SELECT COUNT(*) FROM invoice "
            "WHERE EXTRACT(YEAR FROM invoicedate) = 2013"
        )
        kept = filter_evidence_for_question(
            [item], "How many invoices were issued during 2013?"
        )
        assert len(kept) == 1

    def test_limit_mismatch_dropped(self):
        item = _example_item(
            "SELECT c.firstname, SUM(i.total) AS spend FROM invoice i "
            "JOIN customer c ON i.customerid = c.customerid "
            "GROUP BY c.customerid ORDER BY spend DESC LIMIT 10"
        )
        kept = filter_evidence_for_question([item], self.ALL_TIME_Q)
        assert kept == []

    def test_matching_limit_kept(self):
        item = _example_item(
            "SELECT c.firstname, SUM(i.total) AS spend FROM invoice i "
            "JOIN customer c ON i.customerid = c.customerid "
            "GROUP BY c.customerid ORDER BY spend DESC LIMIT 5"
        )
        kept = filter_evidence_for_question([item], self.ALL_TIME_Q)
        assert len(kept) == 1

    def test_entity_literal_mismatch_dropped(self):
        item = _example_item(
            "SELECT s.name FROM missions m "
            "WHERE m.organization_id = (SELECT organization_id "
            "FROM organizations WHERE name = 'ULA')"
        )
        kept = filter_evidence_for_question(
            [item], "Which launch site was used for missions flown by SpaceX?"
        )
        assert kept == []

    def test_entity_literal_match_kept(self):
        item = _example_item(
            "SELECT s.name FROM missions m "
            "WHERE m.organization_id = (SELECT organization_id "
            "FROM organizations WHERE name = 'SpaceX')"
        )
        kept = filter_evidence_for_question(
            [item], "Which launch site was used for missions flown by SpaceX?"
        )
        assert len(kept) == 1

    def test_unsupported_where_dropped(self):
        item = _example_item(
            "SELECT name FROM artist WHERE genreid = 3"
        )
        kept = filter_evidence_for_question(
            [item], "List all artist names"
        )
        assert kept == []

    def test_non_example_evidence_passes_through(self):
        schema_doc = {
            "rank": 1,
            "doc_id": "track",
            "doc_type": "schema_table",
            "source": "chinook_schema_docs.json",
            "content": "Table track: unitprice numeric. SQL: not an example line",
        }
        glossary = {
            "rank": 2,
            "doc_id": "revenue",
            "doc_type": "business_glossary",
            "source": "business_glossary.json",
            "content": "Revenue is SUM(invoice.total).",
        }
        kept = filter_evidence_for_question(
            [schema_doc, glossary], self.ALL_TIME_Q
        )
        assert len(kept) == 2

    def test_clean_example_kept(self):
        item = _example_item(
            "SELECT billingcountry, SUM(total) AS revenue FROM invoice "
            "GROUP BY billingcountry ORDER BY revenue DESC"
        )
        kept = filter_evidence_for_question(
            [item], "Show revenue by billing country"
        )
        assert len(kept) == 1


# ── Fix 4: distinct-entity semantics ─────────────────────────────────────────


class TestDistinctEntitySemantics:
    QUESTION = (
        "Which launch site and country was used for missions flown by SpaceX?"
    )

    @pytest.mark.asyncio
    async def test_analyzer_marks_distinct_and_where(self):
        analyzer = _orbitiq_analyzer()
        res = await analyzer.analyze(self.QUESTION)
        ops = res.required_operations
        assert ops.distinct is True
        assert ops.where is True

    @pytest.mark.asyncio
    async def test_mission_level_question_not_distinct(self):
        analyzer = _orbitiq_analyzer()
        res = await analyzer.analyze("How many missions did SpaceX fly?")
        assert res.required_operations.distinct is False

    def test_missing_distinct_flagged_for_fan_out_query(self):
        sql = (
            "SELECT s.name AS site, s.country FROM missions m "
            "JOIN launch_sites s ON m.launch_site_id = s.launch_site_id "
            "JOIN organizations o ON m.organization_id = o.organization_id "
            "WHERE o.name = 'SpaceX'"
        )
        ops = RequiredOperations(where=True, distinct=True)
        understanding = _understanding(
            self.QUESTION,
            ["missions", "launch_sites", "organizations"],
            ops=ops,
        )
        diags = verify_semantic_sql(
            sql,
            understanding=understanding,
            question=self.QUESTION,
            schema=_orbitiq_schema(),
        )
        errors = [d for d in diags if d.code == "missing_distinct"]
        assert errors
        assert errors[0].severity == "error"

    def test_group_by_query_clean(self):
        sql = (
            "SELECT s.name AS site, s.country FROM missions m "
            "JOIN launch_sites s ON m.launch_site_id = s.launch_site_id "
            "JOIN organizations o ON m.organization_id = o.organization_id "
            "WHERE o.name = 'SpaceX' "
            "GROUP BY s.name, s.country"
        )
        ops = RequiredOperations(where=True, distinct=True)
        understanding = _understanding(
            self.QUESTION,
            ["missions", "launch_sites", "organizations"],
            ops=ops,
        )
        diags = verify_semantic_sql(
            sql,
            understanding=understanding,
            question=self.QUESTION,
            schema=_orbitiq_schema(),
        )
        assert not [d for d in diags if d.code == "missing_distinct"]

    def test_distinct_select_clean(self):
        sql = (
            "SELECT DISTINCT s.name AS site, s.country FROM missions m "
            "JOIN launch_sites s ON m.launch_site_id = s.launch_site_id "
            "JOIN organizations o ON m.organization_id = o.organization_id "
            "WHERE o.name = 'SpaceX'"
        )
        ops = RequiredOperations(where=True, distinct=True)
        understanding = _understanding(
            self.QUESTION,
            ["missions", "launch_sites", "organizations"],
            ops=ops,
        )
        diags = verify_semantic_sql(
            sql,
            understanding=understanding,
            question=self.QUESTION,
            schema=_orbitiq_schema(),
        )
        assert not [d for d in diags if d.code == "missing_distinct"]


# ── Schema context rendering ─────────────────────────────────────────────────


class TestSchemaContextShape:
    def test_requested_shape_includes_distinct(self):
        understanding = _understanding(
            "q", ["missions"], ops=RequiredOperations(distinct=True)
        )
        context = build_schema_context(understanding)
        assert "distinct=true" in context

    def test_analyzer_selected_columns_rendered(self):
        from backend.src.agents.text_to_sql.schemas import RelevantColumn

        understanding = _understanding("q", ["track"]).model_copy(
            update={
                "relevant_columns": [
                    RelevantColumn(
                        table_name="track",
                        column_name="unitprice",
                        data_type="numeric",
                        score=2.0,
                        reason="matches terms (unitprice)",
                    )
                ]
            }
        )
        context = build_schema_context(understanding)
        assert "Analyzer-selected columns:" in context
        assert "track.unitprice" in context

