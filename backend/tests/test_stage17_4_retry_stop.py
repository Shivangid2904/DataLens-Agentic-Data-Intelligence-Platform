"""
backend/tests/test_stage17_4_retry_stop.py
DataLens Stage 17.4.2 — conservative non-progressing retry detection.

Covers `_sql_fingerprint` / `_has_repeated_failure` unit behaviour and
the graph-level short-circuit in the `validate` and `semantic_verify`
retry paths. All LLM/DB access is mocked; no live services required.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock

from backend.src.db.sql_executor import QueryResult
from backend.src.graph.workflow import (
    _has_repeated_failure,
    _sql_fingerprint,
    build_datalens_graph,
    run_question,
)
from backend.tests.test_graph_workflow import _pipeline
from backend.tests.test_sql_generation import FakeLLM, _json_sql


_DISCONNECTED_SQL = (
    "SELECT a.title, COUNT(t.trackid) AS c "
    "FROM track t "
    "JOIN album a ON t.albumid = a.albumid "
    "JOIN customer c ON c.customerid = 1"
)


@pytest.fixture
def exec_mock(monkeypatch):
    mock = AsyncMock(
        return_value=QueryResult(
            sql="SELECT name FROM artist LIMIT 100",
            columns=["name"],
            rows=[["A"]],
            row_count=1,
            truncated=False,
            execution_time_ms=1.0,
            sql_hash="deadbeef",
        )
    )
    monkeypatch.setattr("backend.src.graph.workflow.execute_query", mock)
    return mock


# ── Unit: fingerprint ────────────────────────────────────────────────────────


class TestSqlFingerprint:
    def test_formatting_and_case_insensitive(self):
        a = _sql_fingerprint("SELECT  name  FROM artist")
        b = _sql_fingerprint("select name from artist")
        assert a == b
        assert a is not None

    def test_semantic_difference_changes_fingerprint(self):
        a = _sql_fingerprint("SELECT name FROM artist")
        b = _sql_fingerprint("SELECT artistid FROM artist")
        assert a != b

    def test_unparseable_sql_uses_text_fallback(self):
        bad = "WITH x AS (SELECT 1)"
        # sqlglot may or may not parse this; either way identical input
        # must fingerprint identically and never return None.
        assert _sql_fingerprint(bad) == _sql_fingerprint(bad)
        assert _sql_fingerprint(bad) is not None

    def test_empty_and_non_string_fail_open(self):
        assert _sql_fingerprint("") is None
        assert _sql_fingerprint("   ") is None
        assert _sql_fingerprint(None) is None
        assert _sql_fingerprint(123) is None  # type: ignore[arg-type]


# ── Unit: repeated-failure predicate ─────────────────────────────────────────


class TestHasRepeatedFailure:
    def _log(self, sql, error_type, outcome="validation_failed"):
        return [
            {
                "attempt": 1,
                "outcome": outcome,
                "sql": sql,
                "error_type": error_type,
            }
        ]

    def test_identical_sql_same_error_repeats(self):
        log = self._log("SELECT badcol FROM artist", "UnknownColumnError")
        assert _has_repeated_failure(
            log, _sql_fingerprint("select badcol from artist"),
            "UnknownColumnError",
        )

    def test_changed_sql_allows_retry(self):
        log = self._log("SELECT badcol FROM artist", "UnknownColumnError")
        assert not _has_repeated_failure(
            log, _sql_fingerprint("SELECT othercol FROM artist"),
            "UnknownColumnError",
        )

    def test_same_sql_different_error_allows_retry(self):
        log = self._log("SELECT badcol FROM artist", "SQLParseError")
        assert not _has_repeated_failure(
            log, _sql_fingerprint("SELECT badcol FROM artist"),
            "UnknownColumnError",
        )

    def test_same_error_different_sql_allows_retry(self):
        log = self._log("SELECT badcol FROM artist", "UnknownColumnError")
        assert not _has_repeated_failure(
            log, _sql_fingerprint("SELECT badcol2 FROM artist"),
            "UnknownColumnError",
        )

    def test_empty_log_and_missing_key_fail_open(self):
        assert not _has_repeated_failure([], "key", "UnknownColumnError")
        assert not _has_repeated_failure(None, "key", "UnknownColumnError")
        assert not _has_repeated_failure(
            self._log("SELECT 1", "UnknownColumnError"), None,
            "UnknownColumnError",
        )
        assert not _has_repeated_failure(
            self._log("SELECT 1", "UnknownColumnError"), "key", None
        )


# ── Graph: validate retry path ───────────────────────────────────────────────


class TestValidateRetryStop:
    @pytest.mark.asyncio
    async def test_identical_sql_repeated_failure_short_circuits(self, exec_mock):
        pipeline, llm = await _pipeline(
            lambda s, u: _json_sql("SELECT badcol FROM artist")
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "validation_failed"
        # Two failures observed, third generation never attempted.
        assert response["attempts"] == 2
        assert len(llm.calls) == 2
        assert response["retry_stop_reason"] == "repeated_sql"
        assert response["error_message"]
        assert exec_mock.await_count == 0
        outcomes = [a["outcome"] for a in response["attempts_log"]]
        assert outcomes == ["validation_failed", "validation_failed"]

    @pytest.mark.asyncio
    async def test_formatting_variant_repeat_still_short_circuits(
        self, exec_mock
    ):
        responses = iter(
            [
                "SELECT badcol FROM artist",
                "  select   badcol\nfrom   artist  ",
            ]
        )
        pipeline, llm = await _pipeline(lambda s, u: _json_sql(next(responses)))
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "validation_failed"
        assert response["attempts"] == 2
        assert len(llm.calls) == 2
        assert response["retry_stop_reason"] == "repeated_sql"

    @pytest.mark.asyncio
    async def test_first_failure_still_retries(self, exec_mock):
        responses = iter(
            [
                "SELECT badcol FROM artist",
                "SELECT name FROM artist",
            ]
        )
        pipeline, llm = await _pipeline(lambda s, u: _json_sql(next(responses)))
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "completed"
        assert response["attempts"] == 2
        assert len(llm.calls) == 2
        assert response.get("retry_stop_reason") is None

    @pytest.mark.asyncio
    async def test_changed_sql_retries_to_exhaustion(self, exec_mock):
        # Same error class, different SQL each attempt: no short-circuit,
        # max-attempts bound still applies.
        responses = iter(
            [
                "SELECT badcol1 FROM artist",
                "SELECT badcol2 FROM artist",
                "SELECT badcol3 FROM artist",
            ]
        )
        pipeline, llm = await _pipeline(lambda s, u: _json_sql(next(responses)))
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "validation_failed"
        assert response["attempts"] == pipeline.llm_settings.max_attempts
        assert len(llm.calls) == pipeline.llm_settings.max_attempts
        assert response.get("retry_stop_reason") is None
        assert exec_mock.await_count == 0


# ── Graph: semantic_verify retry path ────────────────────────────────────────


class TestSemanticRetryStop:
    @pytest.mark.asyncio
    async def test_identical_sql_semantic_repeat_short_circuits(
        self, exec_mock
    ):
        pipeline, llm = await _pipeline(
            lambda s, u: _json_sql(_DISCONNECTED_SQL)
        )
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        assert response["status"] == "semantic_failed"
        assert response["attempts"] == 2
        assert len(llm.calls) == 2
        assert response["retry_stop_reason"] == "repeated_sql_semantic"
        assert response["error_message"]
        assert exec_mock.await_count == 0
        outcomes = [a["outcome"] for a in response["attempts_log"]]
        assert outcomes.count("semantic_failed") == 2

    @pytest.mark.asyncio
    async def test_changed_sql_semantic_failure_retries(self, exec_mock):
        variants = [
            _DISCONNECTED_SQL,
            (
                "SELECT al.title, COUNT(tr.trackid) AS c "
                "FROM track tr "
                "JOIN album al ON tr.albumid = al.albumid "
                "JOIN customer cu ON cu.customerid = 1"
            ),
            "SELECT name FROM artist",
        ]
        responses = iter(_json_sql(sql) for sql in variants)
        pipeline, llm = await _pipeline(lambda s, u: next(responses))
        graph = build_datalens_graph(pipeline)
        response = await run_question(graph, "List artist names")

        # Two distinct semantic failures retry normally; the third,
        # valid attempt completes — proving changed SQL never trips
        # the guard on the semantic path.
        assert response["status"] == "completed"
        assert response["attempts"] == 3
        assert len(llm.calls) == 3
        assert response.get("retry_stop_reason") is None
