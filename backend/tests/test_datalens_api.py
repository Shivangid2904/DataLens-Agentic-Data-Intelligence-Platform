"""
backend/tests/test_datalens_api.py
DataLens Stage 10 Wave 4 — /api/datalens/query endpoint tests.

The graph's LLM and SQL executor are mocked; the real LangGraph workflow,
analytics, verification, and ChartSpec run end-to-end.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.src.api.main import create_app
from backend.src.db.sql_executor import QueryResult
from backend.src.mcp_servers.context import DataLensMCPContext
from backend.tests.test_analytics_stage10 import _cfg
from backend.tests.test_sql_generation import FakeLLM, _json_sql, _schema


async def _make_ctx(responder=None):
    from backend.src.agents.text_to_sql.pipeline import (
        build_text_to_sql_pipeline,
    )

    llm = FakeLLM(responder or (lambda s, u: _json_sql("SELECT name FROM artist")))
    pipeline = await build_text_to_sql_pipeline(
        cfg=_cfg(), llm=llm, schema=_schema()
    )
    return DataLensMCPContext(pg_config=_cfg(), text_to_sql=pipeline)


def _app_with_ctx(monkeypatch, ctx):
    async def fake_build(*a, **k):
        return ctx

    monkeypatch.setattr(
        "backend.src.api.datalens_router.build_default_context", fake_build
    )
    return create_app()


@pytest.fixture
def client_factory(monkeypatch):
    def _make(ctx):
        return TestClient(_app_with_ctx(monkeypatch, ctx))
    return _make


class TestDataLensQueryEndpoint:
    def test_success_response_contract(self, monkeypatch, client_factory):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query",
            AsyncMock(
                return_value=QueryResult(
                    sql="SELECT name FROM artist LIMIT 100",
                    columns=["name"],
                    rows=[["A"], ["B"]],
                    row_count=2,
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
        assert body["status"] == "completed"
        assert body["question"] == "List artist names"
        assert body["columns"] == ["name"]
        assert body["rows"] == [["A"], ["B"]]
        assert body["row_count"] == 2
        assert body["chart_spec"]["chart_type"] in ("bar", "table", "kpi", "histogram")
        assert body["analytics"]["column_count"] == 1
        assert body["result_verification"]["row_count"] == 2
        assert body["answer_summary"]

    def test_empty_result(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query",
            AsyncMock(
                return_value=QueryResult(
                    sql="SELECT name FROM artist WHERE false",
                    columns=["name"],
                    rows=[],
                    row_count=0,
                    truncated=False,
                    execution_time_ms=0.5,
                    sql_hash="e",
                )
            ),
        )
        import asyncio
        context = asyncio.run(_make_ctx())
        app = _app_with_ctx(monkeypatch, context)
        with TestClient(app) as client:
            resp = client.post(
                "/api/datalens/query",
                json={"question": "artists in Atlantis"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["row_count"] == 0
        assert body["chart_spec"]["chart_type"] == "table"

    def test_abstained_question(self, monkeypatch):
        import asyncio
        context = asyncio.run(_make_ctx())
        app = _app_with_ctx(monkeypatch, context)
        with TestClient(app) as client:
            resp = client.post(
                "/api/datalens/query",
                json={"question": "xyzzy frobnicate flux capacitor"},
            )
        assert resp.status_code == 200
        assert resp.json()["status"] == "abstained"

    def test_unavailable_without_pipeline(self, monkeypatch):
        async def fake_build(*a, **k):
            return DataLensMCPContext()

        monkeypatch.setattr(
            "backend.src.api.datalens_router.build_default_context", fake_build
        )
        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/datalens/query", json={"question": "hi"}
            )
        assert resp.status_code == 503
        assert resp.json()["error"] == "ServiceUnavailable"

    def test_request_validation(self, monkeypatch):
        import asyncio
        context = asyncio.run(_make_ctx())
        app = _app_with_ctx(monkeypatch, context)
        with TestClient(app) as client:
            resp = client.post("/api/datalens/query", json={"question": ""})
            resp2 = client.post("/api/datalens/query", json={})
        assert resp.status_code == 422
        assert resp2.status_code == 422
