"""
backend/tests/test_stage18_reliability.py
Stage 18.2/18.3 — REST timeout parity, request-ID propagation, sanitized
errors, and qualified GROUP BY grain matching.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.src.analytics.result_verification import verify_result
from backend.src.api import datalens_router as dr
from backend.src.api.main import create_app
from backend.src.db.sql_executor import QueryResult
from backend.tests.test_datalens_api import _app_with_ctx, _make_ctx


def _slow_run_question(*args, **kwargs):
    async def _coro(*a, **k):
        await asyncio.sleep(30)
        return {}

    return _coro(*args, **kwargs)


class TestRestTimeout:
    def test_rest_timeout_returns_504(self, monkeypatch):
        async def fake_build(*a, **k):
            return await _make_ctx()

        monkeypatch.setattr(dr, "build_default_context", fake_build)
        monkeypatch.setattr(dr, "run_question", _slow_run_question)
        monkeypatch.setattr(dr, "SSE_QUERY_TIMEOUT_SECONDS", 0.05)

        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/datalens/query", json={"question": "slow question"}
            )
        assert resp.status_code == 504
        body = resp.json()
        assert body["error"] == "TimeoutError"
        assert body["detail"] == "The query exceeded the allowed execution time."
        assert body["status_code"] == 504

    def test_timeout_response_is_sanitized(self, monkeypatch):
        async def fake_build(*a, **k):
            return await _make_ctx()

        monkeypatch.setattr(dr, "build_default_context", fake_build)
        monkeypatch.setattr(dr, "run_question", _slow_run_question)
        monkeypatch.setattr(dr, "SSE_QUERY_TIMEOUT_SECONDS", 0.05)

        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/datalens/query", json={"question": "slow question"}
            )
        text = resp.text.lower()
        assert "traceback" not in text
        assert "password" not in text
        assert "api_key" not in text


class TestRequestIdAndErrors:
    def test_request_id_propagates_to_response_and_header(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query",
            AsyncMock(
                return_value=QueryResult(
                    sql="SELECT name FROM artist LIMIT 100",
                    columns=["name"],
                    rows=[["A"]],
                    row_count=1,
                    truncated=False,
                    execution_time_ms=1.0,
                    sql_hash="h",
                )
            ),
        )
        import asyncio

        context = asyncio.run(_make_ctx())
        app = _app_with_ctx(monkeypatch, context)
        with TestClient(app) as client:
            resp = client.post(
                "/api/datalens/query", json={"question": "List artist names"}
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["request_id"]
        # Same ID in body, response header, and honored inbound header.
        assert resp.headers["x-request-id"] == body["request_id"]

        resp2 = client.post(
            "/api/datalens/query",
            json={"question": "List artist names"},
            headers={"X-Request-ID": "test-rid-123"},
        )
        assert resp2.json()["request_id"] == "test-rid-123"
        assert resp2.headers["x-request-id"] == "test-rid-123"

    def test_internal_error_is_sanitized(self, monkeypatch):
        async def fake_build(*a, **k):
            return await _make_ctx()

        async def boom(*a, **k):
            raise RuntimeError("sk-live-secret-internal-detail")

        monkeypatch.setattr(dr, "build_default_context", fake_build)
        monkeypatch.setattr(dr, "run_question", boom)

        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/datalens/query", json={"question": "hi"}
            )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "InternalServerError"
        assert "sk-live-secret" not in resp.text
        assert "traceback" not in resp.text.lower()


class TestQualifiedGrainMatching:
    CHINOOK_SQL = (
        "SELECT artist.name AS artist, COUNT(album.albumid) AS album_count "
        "FROM album JOIN artist ON album.artistid = artist.artistid "
        "GROUP BY artist.name"
    )

    def _diag_codes(self, question: str, sql: str) -> list[str]:
        rv = verify_result(
            question=question,
            columns=["artist", "album_count"],
            rows=[["A", 1]],
            generated_sql=sql,
        )
        return [d.code for d in rv.diagnostics]

    def test_qualified_group_by_matches_grain(self):
        codes = self._diag_codes(
            "How many albums are available for each artist?",
            self.CHINOOK_SQL,
        )
        assert "grain_mismatch" not in codes

    def test_genuine_grain_mismatch_still_detected(self):
        wrong_sql = (
            "SELECT genre.name AS artist, COUNT(album.albumid) AS album_count "
            "FROM album JOIN genre ON album.genreid = genre.genreid "
            "GROUP BY genre.name"
        )
        codes = self._diag_codes(
            "How many albums are available for each artist?", wrong_sql
        )
        assert "grain_mismatch" in codes

    def test_unqualified_unrelated_group_still_detected(self):
        codes = self._diag_codes(
            "How many albums are available for each artist?",
            "SELECT country.name AS artist, COUNT(*) AS album_count "
            "FROM album GROUP BY country.name",
        )
        assert "grain_mismatch" in codes
