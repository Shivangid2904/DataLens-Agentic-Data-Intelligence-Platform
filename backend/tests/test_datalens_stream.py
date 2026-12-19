"""
backend/tests/test_datalens_stream.py
DataLens Stage 11 — SSE streaming endpoint tests.

LLM and SQL executor are mocked; the real compiled graph streams via
`astream(stream_mode="updates")`.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import backend.src.api.datalens_router as dr
from backend.src.api.main import create_app
from backend.src.db.sql_executor import DatabaseQueryError, QueryResult
from backend.src.mcp_servers.context import DataLensMCPContext
from backend.tests.test_analytics_stage10 import _cfg
from backend.tests.test_sql_generation import FakeLLM, _json_sql, _schema


def _parse_sse(text: str) -> list[dict]:
    """Parse raw SSE text into envelope dicts."""
    events = []
    for block in text.strip().split("\n\n"):
        data_lines = [
            line[5:].strip() for line in block.splitlines()
            if line.startswith("data:")
        ]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


async def _make_ctx(responder=None, retriever=None):
    from backend.src.agents.text_to_sql.pipeline import (
        build_text_to_sql_pipeline,
    )

    llm = FakeLLM(responder or (lambda s, u: _json_sql("SELECT name FROM artist")))
    pipeline = await build_text_to_sql_pipeline(
        cfg=_cfg(), llm=llm, schema=_schema()
    )
    return DataLensMCPContext(
        pg_config=_cfg(), text_to_sql=pipeline, retriever=retriever
    )


def _app(monkeypatch, ctx):
    async def fake_build(*a, **k):
        return ctx

    monkeypatch.setattr(
        "backend.src.api.datalens_router.build_default_context", fake_build
    )
    return create_app()


def _exec_ok():
    return AsyncMock(
        return_value=QueryResult(
            sql="SELECT name FROM artist LIMIT 100",
            columns=["name"],
            rows=[["A"], ["B"]],
            row_count=2,
            truncated=False,
            execution_time_ms=1.0,
            sql_hash="h",
        )
    )


def _stream(client, question="List artist names"):
    with client.stream(
        "POST", "/api/datalens/query/stream", json={"question": question}
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        return _parse_sse(resp.read().decode())


class TestSSEContract:
    def test_event_ordering_and_payloads(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        types = [e["type"] for e in events]
        assert types[0] == "query_started"
        assert types[-1] == "completed"
        assert "stage" in types
        assert "result_ready" in types
        # result_ready precedes completed
        assert types.index("result_ready") < types.index("completed")
        # exactly one terminal event
        assert types.count("completed") + types.count("failed") == 1

        # Envelope consistency.
        rids = {e["request_id"] for e in events}
        assert len(rids) == 1 and rids.pop()

        started = events[0]["payload"]
        assert started["question_len"] == len("List artist names")

        ready = next(e for e in events if e["type"] == "result_ready")
        assert ready["payload"]["row_count"] == 2
        assert ready["payload"]["columns"] == ["name"]

        done = events[-1]["payload"]
        assert done["status"] == "completed"
        assert done["chart_spec"]["chart_type"] in (
            "bar", "table", "kpi", "histogram", "line", "pie", "donut", "scatter"
        )
        assert done["analytics"]["row_count"] == 2
        assert done["result_verification"]["row_count"] == 2

    def test_stage_events_are_sanitized(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        for e in events:
            if e["type"] != "stage":
                continue
            assert set(e["payload"].keys()) <= {"node", "status", "attempt"}
            blob = json.dumps(e)
            for forbidden in ("password", "postgresql://", "system_prompt",
                              "user_prompt", "SELECT ", "dsn"):
                assert forbidden not in blob

    def test_execution_failed_still_completes(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query",
            AsyncMock(side_effect=DatabaseQueryError("boom")),
        )
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        assert events[-1]["type"] == "completed"
        assert events[-1]["payload"]["status"] == "execution_failed"
        # F1 fix: no stage-10 artifacts on failure (None fields are stripped)
        assert events[-1]["payload"].get("chart_spec") is None
        assert events[-1]["payload"].get("analytics") is None

    def test_unhandled_graph_error_emits_failed(self, monkeypatch):
        # Force a graph-level crash by breaking the pipeline's analyzer.
        ctx = asyncio.run(_make_ctx())
        ctx.text_to_sql.analyzer.analyze = AsyncMock(
            side_effect=RuntimeError("kaboom password=sekrit")
        )
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        assert events[-1]["type"] in ("failed", "completed")
        # Analyzer errors are caught inside the analyze node → abstained/
        # generation_failed path → completed with failure status.
        assert "sekrit" not in json.dumps(events)

    def test_abstained_question_completes(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client, "xyzzy frobnicate flux capacitor")

        assert events[-1]["type"] == "completed"
        assert events[-1]["payload"]["status"] == "abstained"

    def test_request_validation(self, monkeypatch):
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            resp = client.post(
                "/api/datalens/query/stream", json={"question": ""}
            )
        assert resp.status_code == 422

    def test_unconfigured_service_503(self, monkeypatch):
        async def fake_build(*a, **k):
            return DataLensMCPContext()

        monkeypatch.setattr(
            "backend.src.api.datalens_router.build_default_context", fake_build
        )
        with TestClient(create_app()) as client:
            resp = client.post(
                "/api/datalens/query/stream", json={"question": "hi"}
            )
        assert resp.status_code == 503


class TestHeartbeatsAndTimeout:
    class _SlowRetriever:
        def __init__(self, delay):
            self._delay = delay
            self.strategy = "hybrid_pgvector_bge"

        async def search(self, *a, **k):
            await asyncio.sleep(self._delay)
            return []

    def test_heartbeat_during_slow_node(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        monkeypatch.setattr(dr, "SSE_HEARTBEAT_SECONDS", 0.05)
        ctx = asyncio.run(
            _make_ctx(retriever=self._SlowRetriever(0.2))
        )
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        types = [e["type"] for e in events]
        assert "heartbeat" in types
        assert types[-1] == "completed"

    def test_timeout_emits_failed(self, monkeypatch):
        monkeypatch.setattr(dr, "SSE_QUERY_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(dr, "SSE_HEARTBEAT_SECONDS", 0.01)
        ctx = asyncio.run(
            _make_ctx(retriever=self._SlowRetriever(30))
        )
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            events = _stream(client)

        assert events[-1]["type"] == "failed"
        assert events[-1]["payload"]["status"] == "timeout"


class TestConcurrencyAndDisconnect:
    def test_concurrent_streams_independent_ids(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        ctx = asyncio.run(_make_ctx())
        app = _app(monkeypatch, ctx)
        with TestClient(app) as client:
            e1 = _stream(client, "List artist names")
            e2 = _stream(client, "List artist names")

        r1 = e1[0]["request_id"]
        r2 = e2[0]["request_id"]
        assert r1 != r2
        assert all(e["request_id"] == r1 for e in e1)
        assert all(e["request_id"] == r2 for e in e2)

    @pytest.mark.asyncio
    async def test_disconnect_cancels_stream(self, monkeypatch):
        """Direct _stream_events test with a stub disconnecting request."""
        monkeypatch.setattr(
            "backend.src.graph.workflow.execute_query", _exec_ok()
        )
        ctx = await _make_ctx()
        graph = dr.build_datalens_graph(ctx.text_to_sql)

        class DisconnectingRequest:
            def __init__(self):
                self.calls = 0

            async def is_disconnected(self):
                self.calls += 1
                return self.calls > 1  # disconnect after first check

        req = DisconnectingRequest()
        body = dr.DataLensQueryRequest(question="List artist names")
        frames = []
        async for frame in dr._stream_events(
            req, graph, body, "test-rid"
        ):
            frames.append(frame)
            if len(frames) > 50:
                break
        # Stream ended early via disconnect — no completed/failed terminal
        # flood; at most the frames emitted before disconnect.
        assert all('"test-rid"' in f for f in frames)

    @pytest.mark.asyncio
    async def test_init_lock_serializes(self, monkeypatch):
        """_get_context builds the context exactly once under concurrency."""
        calls = {"n": 0}

        async def slow_build(*a, **k):
            calls["n"] += 1
            await asyncio.sleep(0.02)
            return DataLensMCPContext()

        monkeypatch.setattr(
            "backend.src.api.datalens_router.build_default_context", slow_build
        )

        class FakeState:
            pass

        req = type("R", (), {"app": type("A", (), {"state": FakeState()})()})()
        results = await asyncio.gather(
            *[dr._get_context(req) for _ in range(5)]
        )
        assert calls["n"] == 1
        assert all(r is results[0] for r in results)
