"""
backend/tests/test_wave7_semantic.py
DataLens Stage 7, Wave 7 — Join reasoning & semantic SQL verification.

Offline tests: mocked LLM, no database, no Ollama. Covers the semantic
verifier rules, generator integration (semantic_failed -> bounded
correction), warning vs error severity, and false-positive prevention.
"""

from __future__ import annotations

import pytest

from backend.src.agents.text_to_sql.schemas import (
    QuestionUnderstandingResult,
    RelevantTable,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.semantic_verifier import (
    semantic_error_summary,
    verify_semantic_sql,
)
from backend.src.agents.text_to_sql.sql_generator import SQLGenerator
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    TableSchema,
)
from backend.src.db.sql_validator import SQLValidator
from backend.tests.test_sql_generation import FakeLLM, _json_sql


def _col(name: str, dtype: str = "character varying") -> ColumnInfo:
    return ColumnInfo(name=name, data_type=dtype, is_nullable=True)


def _tbl(name, cols, pks, fks):
    return TableSchema(
        table_name=name,
        columns=[_col(c, "integer" if c.endswith("id") else "character varying") for c in cols],
        primary_keys=pks,
        foreign_keys=[
            ForeignKey(column=f[0], referenced_table=f[1], referenced_column=f[2])
            for f in fks
        ],
    )


def _chinook_schema() -> DatabaseSchema:
    return DatabaseSchema(
        database="datalens",
        tables=[
            _tbl("mediatype", ["mediatypeid", "name"], ["mediatypeid"], []),
            _tbl(
                "track",
                ["trackid", "name", "mediatypeid", "genreid", "unitprice", "milliseconds"],
                ["trackid"],
                [("mediatypeid", "mediatype", "mediatypeid"), ("genreid", "genre", "genreid")],
            ),
            _tbl("genre", ["genreid", "name"], ["genreid"], []),
            _tbl(
                "invoiceline",
                ["invoicelineid", "invoiceid", "trackid", "unitprice", "quantity"],
                ["invoicelineid"],
                [("invoiceid", "invoice", "invoiceid"), ("trackid", "track", "trackid")],
            ),
            _tbl(
                "invoice",
                ["invoiceid", "customerid", "total"],
                ["invoiceid"],
                [("customerid", "customer", "customerid")],
            ),
            _tbl(
                "customer",
                ["customerid", "firstname", "lastname", "supportrepid"],
                ["customerid"],
                [("supportrepid", "employee", "employeeid")],
            ),
            _tbl("employee", ["employeeid", "firstname", "lastname"], ["employeeid"], []),
        ],
    )


SCHEMA = _chinook_schema()
TABLE_NAMES = [t.table_name for t in SCHEMA.tables]


def _understanding(tables, question="q") -> QuestionUnderstandingResult:
    return QuestionUnderstandingResult(
        question=question,
        relevant_tables=[RelevantTable(table_name=t, score=1.0, reason="test") for t in tables],
        support_status=SchemaSupportStatus.SUPPORTED,
        reasoning_summary="test",
    )


def _verify(sql: str, question: str, tables=None) -> list:
    understanding = _understanding(tables or TABLE_NAMES, question)
    return verify_semantic_sql(
        sql, understanding=understanding, question=question, schema=SCHEMA
    )


JOIN05_Q = (
    "Which media types are used by the most tracks? "
    "Show the media type name and track count for the top 5."
)
JOIN05_BAD = (
    "SELECT mediatype.name, COUNT(track.trackid) AS track_count "
    "FROM mediatype JOIN track ON mediatype.mediatypeid = track.mediatypeid "
    "JOIN invoiceline ON track.trackid = invoiceline.trackid "
    "JOIN invoice ON invoiceline.invoiceid = invoice.invoiceid "
    "JOIN customer ON invoice.customerid = customer.customerid "
    "JOIN employee ON customer.supportrepid = employee.employeeid "
    "GROUP BY mediatype.name ORDER BY track_count DESC LIMIT 5"
)
JOIN05_GOOD = (
    "SELECT m.name AS media_type, COUNT(t.trackid) AS track_count "
    "FROM track t JOIN mediatype m ON m.mediatypeid = t.mediatypeid "
    "GROUP BY m.name ORDER BY track_count DESC LIMIT 5"
)

CX03_Q = (
    "Which customers have spent the most? "
    "Show the customer name and total invoice amount for the top 5 customers."
)
CX03_BAD = (
    "SELECT c.firstname || ' ' || c.lastname AS customer_name, SUM(i.total) "
    "FROM customer c JOIN invoice i ON c.customerid = i.customerid "
    "JOIN invoiceline il ON i.invoiceid = il.invoiceid "
    "GROUP BY c.firstname, c.lastname ORDER BY 2 DESC LIMIT 5"
)
CX03_GOOD = (
    "SELECT c.firstname || ' ' || c.lastname AS customer_name, SUM(i.total) "
    "FROM customer c JOIN invoice i ON c.customerid = i.customerid "
    "GROUP BY c.firstname, c.lastname ORDER BY 2 DESC LIMIT 5"
)

MULTI05_Q = (
    "Which employees generated the most invoice revenue? "
    "Show the employee name and total invoice amount for the top 5 employees."
)
MULTI05_SQL = (
    "SELECT e.firstname || ' ' || e.lastname AS employee_name, SUM(i.total) "
    "FROM employee e JOIN customer c ON c.supportrepid = e.employeeid "
    "JOIN invoice i ON i.customerid = c.customerid "
    "GROUP BY e.firstname, e.lastname ORDER BY 2 DESC LIMIT 5"
)


class TestGrainMultiplyingJoin:
    def test_tf_join_05_spurious_chain_flagged(self):
        diags = _verify(JOIN05_BAD, JOIN05_Q)
        errors = [d for d in diags if d.severity == "error"]
        assert errors, "expected grain-multiplying join diagnostics"
        assert any(d.code == "grain_multiplying_join" for d in errors)
        assert "invoiceline" in errors[0].tables or any(
            "invoiceline" in d.tables for d in errors
        )

    def test_clean_media_type_query_passes(self):
        diags = _verify(JOIN05_GOOD, JOIN05_Q)
        assert not [d for d in diags if d.severity == "error"]

    def test_tf_cx_03_invoice_line_multiplication_flagged(self):
        diags = _verify(CX03_BAD, CX03_Q)
        errors = [d for d in diags if d.severity == "error" and d.code == "grain_multiplying_join"]
        assert errors
        assert errors[0].tables == ["invoiceline"]

    def test_clean_customer_spend_query_passes(self):
        diags = _verify(CX03_GOOD, CX03_Q)
        assert not [d for d in diags if d.severity == "error"]


class TestLegitimateJoins:
    def test_employee_revenue_bridge_table_only_warns(self):
        # customer is a required bridge (employee -> customer -> invoice);
        # it must not be an error even though it contributes no columns.
        diags = _verify(MULTI05_SQL, MULTI05_Q)
        assert not [d for d in diags if d.severity == "error"]
        warnings = [d for d in diags if d.severity == "warning"]
        assert any(d.code == "non_contributing_join" for d in warnings)

    def test_artist_revenue_four_table_query_passes(self):
        sql = (
            "SELECT ar.name, SUM(il.quantity * il.unitprice) "
            "FROM invoiceline il JOIN track t ON t.trackid = il.trackid "
            "JOIN genre g ON g.genreid = t.genreid "
            "GROUP BY g.name ORDER BY 2 DESC"
        )
        q = "What is the total sales revenue for each genre?"
        diags = _verify(sql, q, tables=["invoiceline", "track", "genre"])
        assert not [d for d in diags if d.severity == "error"]

    def test_where_clause_counts_as_contribution(self):
        sql = (
            "SELECT g.name, COUNT(t.trackid) FROM track t "
            "JOIN genre g ON g.genreid = t.genreid "
            "JOIN invoiceline il ON t.trackid = il.trackid "
            "WHERE il.quantity > 1 GROUP BY g.name"
        )
        q = "Which genres have tracks with invoice line quantity above 1?"
        diags = _verify(sql, q)
        assert not [d for d in diags if d.code == "grain_multiplying_join"]

    def test_question_mention_suppresses_error(self):
        # When the question names the joined entity, the join is intentional.
        sql = (
            "SELECT t.name, COUNT(il.invoicelineid) FROM track t "
            "JOIN invoiceline il ON t.trackid = il.trackid GROUP BY t.name"
        )
        q = "Show invoice line counts per track name."
        diags = _verify(sql, q)
        assert not [d for d in diags if d.severity == "error"]

    def test_disconnected_tables_flagged(self):
        sql = (
            "SELECT m.name, i.total FROM mediatype m, invoice i "
            "JOIN customer c ON c.customerid = i.customerid"
        )
        diags = _verify(sql, "media types and invoice totals")
        assert any(d.code == "disconnected_join_graph" and d.severity == "error" for d in diags)


class TestDistinctGrainProtection:
    JOIN_IL = (
        "SELECT g.name, {agg} FROM track t "
        "JOIN genre g ON g.genreid = t.genreid "
        "JOIN invoiceline il ON t.trackid = il.trackid "
        "GROUP BY g.name"
    )

    def test_count_distinct_trackid_is_safe(self):
        # DISTINCT on the counted entity's column deduplicates the join
        # multiplication — no grain error.
        sql = self.JOIN_IL.format(agg="COUNT(DISTINCT t.trackid) AS c")
        diags = _verify(sql, "How many tracks per genre?")
        assert not [
            d for d in diags
            if d.severity == "error" and d.code == "grain_multiplying_join"
        ]

    def test_plain_count_still_errors(self):
        sql = self.JOIN_IL.format(agg="COUNT(t.trackid) AS c")
        diags = _verify(sql, "How many tracks per genre?")
        assert any(
            d.code == "grain_multiplying_join" and d.severity == "error"
            for d in diags
        )

    def test_count_star_still_errors(self):
        sql = self.JOIN_IL.format(agg="COUNT(*) AS c")
        diags = _verify(sql, "How many tracks per genre?")
        assert any(d.code == "grain_multiplying_join" for d in diags)

    def test_sum_distinct_not_protected(self):
        # SUM(DISTINCT x) dedups values, not rows — grain risk remains even
        # though the summed column belongs to a contributing table.
        sql = self.JOIN_IL.format(agg="SUM(DISTINCT t.unitprice) AS s")
        diags = _verify(sql, "What is the distinct price total per genre?")
        assert any(
            d.code == "grain_multiplying_join" and d.severity == "error"
            for d in diags
        )

    def test_mixed_aggregates_not_protected(self):
        # One protected COUNT does not shield an unprotected SUM — the SUM
        # still reads a contributing table's column while invoiceline stays
        # non-contributing.
        sql = (
            "SELECT g.name, COUNT(DISTINCT t.trackid) AS c, "
            "SUM(t.unitprice) AS s FROM track t "
            "JOIN genre g ON g.genreid = t.genreid "
            "JOIN invoiceline il ON t.trackid = il.trackid "
            "GROUP BY g.name"
        )
        diags = _verify(sql, "track counts and price totals per genre")
        assert any(d.code == "grain_multiplying_join" for d in diags)


class TestCompoundEntityMention:
    def test_spaced_invoice_line_suppresses_error(self):
        # "invoice lines" must match identifier `invoiceline` via compound
        # token forms — the join is then treated as question-mentioned.
        sql = (
            "SELECT g.name, COUNT(t.trackid) AS c FROM track t "
            "JOIN genre g ON g.genreid = t.genreid "
            "JOIN invoiceline il ON t.trackid = il.trackid "
            "GROUP BY g.name"
        )
        q = "Which genres have the most tracks with invoice lines?"
        diags = _verify(sql, q)
        assert not [
            d for d in diags
            if d.severity == "error" and d.code == "grain_multiplying_join"
        ]

    def test_unrelated_spaced_phrase_does_not_match(self):
        # Compound matching must not over-match unrelated concepts.
        forms_sql = (
            "SELECT g.name, COUNT(t.trackid) AS c FROM track t "
            "JOIN genre g ON g.genreid = t.genreid "
            "JOIN invoiceline il ON t.trackid = il.trackid "
            "GROUP BY g.name"
        )
        q = "Which genres have the most tracks in each media type?"
        diags = _verify(forms_sql, q)
        assert any(d.code == "grain_multiplying_join" for d in diags)


class TestDiagnosticContent:
    def test_grain_error_includes_fk_edge(self):
        diags = _verify(JOIN05_BAD, JOIN05_Q)
        grain = [d for d in diags if d.code == "grain_multiplying_join"]
        assert grain
        invoiceline_diag = next(d for d in grain if "invoiceline" in d.tables)
        assert "→" in invoiceline_diag.message
        assert "invoiceid" in invoiceline_diag.message


class TestGeneratorSemanticIntegration:
    def _generator(self, responder):
        llm = FakeLLM(responder)
        validator = SQLValidator(known_tables=set(TABLE_NAMES), max_rows=1000)
        generator = SQLGenerator(
            llm=llm, validator=validator, schema=SCHEMA, max_attempts=3
        )
        return generator, llm

    def test_semantic_error_triggers_correction_then_success(self):
        queue = [JOIN05_BAD, JOIN05_GOOD]

        def respond(_s, _u):
            return _json_sql(queue.pop(0))

        gen, llm = self._generator(respond)
        result = gen.generate(JOIN05_Q, _understanding(TABLE_NAMES, JOIN05_Q))
        assert result.status.value == "success"
        assert result.attempts == 2
        assert result.correction_attempted is True
        outcomes = [r.outcome for r in result.attempts_log]
        assert outcomes == ["semantic_failed", "success"]
        assert result.attempts_log[0].error_type == "SemanticVerificationError"
        assert "grain" in result.attempts_log[0].validation_error or "JOIN" in result.attempts_log[0].validation_error
        # Correction prompt received the semantic diagnostic as feedback
        assert "grain_multiplying" in llm.calls[1][1] or "JOIN" in llm.calls[1][1]

    def test_semantic_exhaustion_returns_validation_failed(self):
        gen, llm = self._generator(lambda _s, _u: _json_sql(JOIN05_BAD))
        result = gen.generate(JOIN05_Q, _understanding(TABLE_NAMES, JOIN05_Q))
        assert result.status.value == "validation_failed"
        assert result.attempts == 3
        assert all(
            r.outcome == "semantic_failed" for r in result.attempts_log
        )
        assert "SemanticVerificationError" in result.validation_error
        assert len(llm.calls) == 3

    def test_warnings_do_not_block_success(self):
        gen, _ = self._generator(lambda _s, _u: _json_sql(MULTI05_SQL))
        result = gen.generate(MULTI05_Q, _understanding(TABLE_NAMES, MULTI05_Q))
        assert result.status.value == "success"
        assert result.attempts == 1
        assert result.semantic_warnings
        assert result.attempts_log[0].outcome == "success"

    def test_valid_query_has_empty_diagnostics(self):
        diags = _verify(JOIN05_GOOD, JOIN05_Q)
        assert semantic_error_summary(diags) == ""
