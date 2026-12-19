"""
backend/tests/test_mcp_servers.py
DataLens Stage 8 — MCP server tests (official `mcp` SDK, MCPServer).

All external services are mocked/injected — no live DB, Ollama, or retriever.
Tools are invoked through `server.call_tool`, which returns a CallToolResult
whose first TextContent carries a JSON payload.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.src.db.config import PostgresConfig
from backend.src.db.introspector import DatabaseSchema
from backend.src.db.sql_executor import QueryResult
from backend.src.mcp_servers import (
    DataLensMCPContext,
    create_datalens_server,
    validator_for_schema,
)
from backend.src.rag.schemas import (
    DocumentChunk,
    RetrievedChunk,
    RetrievalStrategy,
)
from backend.tests.test_sql_generation import FakeLLM, _json_sql, _schema


def _payload(result) -> dict:
    assert result.content, "tool returned no content"
    return json.loads(result.content[0].text)


def _cfg(**overrides) -> PostgresConfig:
    base = dict(
        admin_dsn="postgresql+asyncpg://user:pass@localhost:5432/datalens",
        reader_dsn="postgresql+asyncpg://reader:pass@localhost:5432/datalens",
        pool_size=2,
        pool_recycle=60,
        query_timeout_seconds=5,
        max_result_rows=100,
        strict_mode=False,
        schema_cache_ttl=60,
        sql_excluded_tables=(),
    )
    base.update(overrides)
    return PostgresConfig(**base)


class FakeIntrospector:
    def __init__(self, schema: DatabaseSchema):
        self._schema = schema
        self.calls = 0

    async def introspect(self, engine) -> DatabaseSchema:
        self.calls += 1
        return self._schema


class FakeRetriever:
    def __init__(self, hits=None):
        self.strategy = RetrievalStrategy.HYBRID_PGVECTOR_BGE
        self._hits = hits or []
        self.calls = []

    async def search(self, query, top_k=5, **kwargs):
        self.calls.append((query, top_k, kwargs))
        return self._hits[:top_k]


def _hit() -> RetrievedChunk:
    chunk = DocumentChunk(
        chunk_id="c1",
        doc_id="doc1",
        doc_type="schema_table",
        source="chinook_schema.pdf",
        content="The invoice table stores customer totals.",
        tables=["invoice"],
        columns=["invoice.total"],
        metadata={"page": 3},
    )
    return RetrievedChunk(chunk=chunk, score=0.9, rank=1, retriever="dense")


def _ctx(**kw) -> DataLensMCPContext:
    return DataLensMCPContext(**kw)


# ── 1. Server initialization & tool discovery ─────────────────────────────────


class TestServerInitialization:
    @pytest.mark.asyncio
    async def test_tool_registration_and_discovery(self):
        server = create_datalens_server(_ctx())
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "db_health",
            "list_tables",
            "get_table_schema",
            "validate_sql",
            "execute_readonly_sql",
            "analyze_question",
            "generate_sql",
            "search_knowledge",
        }
        for tool in tools:
            assert tool.description

    @pytest.mark.asyncio
    async def test_tools_have_typed_input_schemas(self):
        server = create_datalens_server(_ctx())
        tools = {t.name: t for t in await server.list_tools()}
        schema_of = lambda t: t.input_schema  # noqa: E731
        assert "table_name" in schema_of(tools["get_table_schema"])["properties"]
        assert "sql" in schema_of(tools["execute_readonly_sql"])["properties"]
        assert "question" in schema_of(tools["generate_sql"])["properties"]
        assert "query" in schema_of(tools["search_knowledge"])["properties"]
        assert "top_k" in schema_of(tools["search_knowledge"])["properties"]


# ── 2. Database tools ─────────────────────────────────────────────────────────


class TestDatabaseTools:
    @pytest.mark.asyncio
    async def test_db_health_unavailable_without_config(self):
        server = create_datalens_server(_ctx())
        out = _payload(await server.call_tool("db_health", {}))
        assert out["ok"] is False
        assert out["error"] == "ServiceUnavailable"

    @pytest.mark.asyncio
    async def test_db_health_connected(self, monkeypatch):
        async def fake_probe(cfg):
            return {"connected": True, "version": "16.2", "in_recovery": False}

        monkeypatch.setattr(
            "backend.src.db.engine.probe_admin_connection", fake_probe
        )
        ctx = _ctx(pg_config=_cfg())
        server = create_datalens_server(ctx)
        out = _payload(await server.call_tool("db_health", {}))
        assert out["ok"] is True
        assert out["connected"] is True
        assert out["version"] == "16.2"
        assert "dsn" not in json.dumps(out).lower()

    @pytest.mark.asyncio
    async def test_list_tables(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.mcp_servers.context.get_admin_engine",
            lambda cfg: object(),
        )
        ctx = _ctx(
            pg_config=_cfg(),
            introspector=FakeIntrospector(_schema()),
        )
        server = create_datalens_server(ctx)
        out = _payload(await server.call_tool("list_tables", {}))
        assert out["ok"] is True
        names = {t["name"] for t in out["tables"]}
        assert {"artist", "album", "track", "customer", "invoice"} <= names

    @pytest.mark.asyncio
    async def test_get_table_schema_found_and_missing(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.mcp_servers.context.get_admin_engine",
            lambda cfg: object(),
        )
        ctx = _ctx(
            pg_config=_cfg(), introspector=FakeIntrospector(_schema())
        )
        server = create_datalens_server(ctx)
        out = _payload(await server.call_tool("get_table_schema", {"table_name": "invoice"}))
        assert out["ok"] is True
        assert out["table"]["table_name"] == "invoice"
        fk_cols = [c["name"] for c in out["table"]["columns"]]
        assert "total" in fk_cols

        missing = _payload(
            await server.call_tool("get_table_schema", {"table_name": "nope"})
        )
        assert missing["ok"] is False
        assert missing["error"] == "TableNotFound"

    @pytest.mark.asyncio
    async def test_get_table_schema_invalid_argument(self):
        server = create_datalens_server(_ctx())
        out = _payload(await server.call_tool("get_table_schema", {"table_name": ""}))
        assert out["ok"] is False
        assert out["error"] == "InvalidArgument"

    @pytest.mark.asyncio
    async def test_validate_sql_accepts_and_rejects(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.mcp_servers.context.get_admin_engine",
            lambda cfg: object(),
        )
        ctx = _ctx(
            pg_config=_cfg(), introspector=FakeIntrospector(_schema())
        )
        server = create_datalens_server(ctx)

        good = _payload(
            await server.call_tool(
                "validate_sql",
                {"sql": "SELECT name FROM artist WHERE artistid > 1 AND artistid < 5"},
            )
        )
        assert good["ok"] is True
        assert good["is_valid"] is True

        bad = _payload(
            await server.call_tool("validate_sql", {"sql": "DROP TABLE artist"})
        )
        assert bad["ok"] is True
        assert bad["is_valid"] is False
        assert bad["error_type"]

        dml = _payload(
            await server.call_tool(
                "validate_sql", {"sql": "DELETE FROM artist WHERE artistid=1"}
            )
        )
        assert dml["is_valid"] is False

    @pytest.mark.asyncio
    async def test_execute_readonly_sql_returns_rows(self, monkeypatch):
        monkeypatch.setattr(
            "backend.src.mcp_servers.context.get_admin_engine",
            lambda cfg: object(),
        )
        fake_result = QueryResult(
            sql="SELECT name FROM artist LIMIT 2",
            columns=["name"],
            rows=[["A"], ["B"]],
            row_count=2,
            truncated=False,
            execution_time_ms=1.5,
            sql_hash="abc123",
        )
        exec_mock = AsyncMock(return_value=fake_result)
        monkeypatch.setattr(
            "backend.src.mcp_servers.datalens_server.execute_query", exec_mock
        )
        ctx = _ctx(
            pg_config=_cfg(), introspector=FakeIntrospector(_schema())
        )
        server = create_datalens_server(ctx)
        out = _payload(
            await server.call_tool(
                "execute_readonly_sql",
                {"sql": "SELECT name FROM artist LIMIT 2"},
            )
        )
        assert out["ok"] is True
        assert out["columns"] == ["name"]
        assert out["rows"] == [["A"], ["B"]]
        assert out["row_count"] == 2
        # Executor received the raw SQL + cfg + a real validator
        args, kwargs = exec_mock.call_args
        assert args[0] == "SELECT name FROM artist LIMIT 2"
        assert kwargs["cfg"].reader_dsn
        assert kwargs["validator"].known_tables

    @pytest.mark.asyncio
    async def test_execute_readonly_sql_validation_error_sanitized(
        self, monkeypatch
    ):
        from backend.src.db.sql_validator import DestructiveStatementError

        monkeypatch.setattr(
            "backend.src.mcp_servers.context.get_admin_engine",
            lambda cfg: object(),
        )
        exec_mock = AsyncMock(
            side_effect=DestructiveStatementError(
                "DROP is not permitted password=hunter2"
            )
        )
        monkeypatch.setattr(
            "backend.src.mcp_servers.datalens_server.execute_query", exec_mock
        )
        ctx = _ctx(
            pg_config=_cfg(), introspector=FakeIntrospector(_schema())
        )
        server = create_datalens_server(ctx)
        out = _payload(
            await server.call_tool("execute_readonly_sql", {"sql": "DROP TABLE x"})
        )
        assert out["ok"] is False
        assert "hunter2" not in json.dumps(out)

    @pytest.mark.asyncio
    async def test_execute_readonly_sql_requires_reader_role(self):
        ctx = _ctx(pg_config=_cfg(reader_dsn=None))
        server = create_datalens_server(ctx)
        out = _payload(
            await server.call_tool(
                "execute_readonly_sql", {"sql": "SELECT 1"}
            )
        )
        assert out["ok"] is False
        assert out["error"] == "ServiceUnavailable"


# ── 3. Text-to-SQL tools ──────────────────────────────────────────────────────


class TestTextToSQLTools:
    async def _pipeline_ctx(self):
        from backend.src.agents.text_to_sql.pipeline import (
            build_text_to_sql_pipeline,
        )

        llm = FakeLLM(lambda _s, _u: _json_sql("SELECT name FROM artist"))
        pipeline = await build_text_to_sql_pipeline(
            cfg=_cfg(), llm_settings=None, llm=llm, schema=_schema()
        )
        return _ctx(pg_config=_cfg(), text_to_sql=pipeline)

    @pytest.mark.asyncio
    async def test_analyze_question(self):
        ctx = await self._pipeline_ctx()
        server = create_datalens_server(ctx)
        out = _payload(
            await server.call_tool(
                "analyze_question", {"question": "List artist names"}
            )
        )
        assert out["ok"] is True
        assert out["support_status"] == "supported"
        assert "artist" in {t["table_name"] for t in out["relevant_tables"]}

    @pytest.mark.asyncio
    async def test_generate_sql_never_executes(self):
        ctx = await self._pipeline_ctx()
        server = create_datalens_server(ctx)
        out = _payload(
            await server.call_tool(
                "generate_sql", {"question": "List artist names"}
            )
        )
        assert out["ok"] is True
        assert out["status"] == "success"
        assert "artist" in out["generated_sql"]
        assert out["attempts"] >= 1
        assert isinstance(out["attempts_log"], list)

    @pytest.mark.asyncio
    async def test_text_to_sql_unavailable(self):
        server = create_datalens_server(_ctx())
        out = _payload(
            await server.call_tool("generate_sql", {"question": "hi"})
        )
        assert out["ok"] is False
        assert out["error"] == "ServiceUnavailable"

    @pytest.mark.asyncio
    async def test_invalid_arguments_rejected(self):
        from mcp.server.mcpserver.exceptions import ToolError

        ctx = await self._pipeline_ctx()
        server = create_datalens_server(ctx)

        # Type mismatches are rejected by the SDK's input-schema validation.
        with pytest.raises(ToolError):
            await server.call_tool("generate_sql", {"question": 123})
        with pytest.raises(ToolError):
            await server.call_tool("search_knowledge", {"query": "x", "top_k": "abc"})

        # Schema-valid but semantically bad args return structured errors.
        for tool, args in [
            ("analyze_question", {"question": ""}),
            ("generate_sql", {"question": "   "}),
            ("validate_sql", {"sql": ""}),
            ("execute_readonly_sql", {"sql": "x" * 9000}),
            ("search_knowledge", {"query": ""}),
        ]:
            out = _payload(await server.call_tool(tool, args))
            assert out["ok"] is False, f"{tool} accepted bad args"


# ── 4. Retrieval tool ─────────────────────────────────────────────────────────


class TestRetrievalTool:
    @pytest.mark.asyncio
    async def test_search_knowledge_returns_evidence(self):
        retriever = FakeRetriever([_hit()])
        server = create_datalens_server(_ctx(retriever=retriever))
        out = _payload(
            await server.call_tool(
                "search_knowledge",
                {"query": "invoice totals", "top_k": 3},
            )
        )
        assert out["ok"] is True
        assert out["strategy"] == "hybrid_pgvector_bge"
        assert len(out["results"]) == 1
        r = out["results"][0]
        assert r["doc_id"] == "doc1"
        assert r["source"] == "chinook_schema.pdf"
        assert r["metadata"] == {"page": 3}
        assert retriever.calls[0][1] == 3

    @pytest.mark.asyncio
    async def test_search_knowledge_unavailable(self):
        server = create_datalens_server(_ctx())
        out = _payload(
            await server.call_tool("search_knowledge", {"query": "x"})
        )
        assert out["ok"] is False
        assert out["error"] == "ServiceUnavailable"

    @pytest.mark.asyncio
    async def test_search_knowledge_bad_top_k(self):
        from mcp.server.mcpserver.exceptions import ToolError

        server = create_datalens_server(_ctx(retriever=FakeRetriever()))
        # Non-integer top_k is rejected by SDK input-schema validation.
        with pytest.raises(ToolError):
            await server.call_tool(
                "search_knowledge", {"query": "x", "top_k": "abc"}
            )
        # Integer but out-of-range top_k is clamped, not an error.
        out = _payload(
            await server.call_tool(
                "search_knowledge", {"query": "x", "top_k": 500}
            )
        )
        assert out["ok"] is True

    @pytest.mark.asyncio
    async def test_search_knowledge_error_sanitized(self):
        class Boom:
            strategy = RetrievalStrategy.HYBRID_PGVECTOR_BGE

            async def search(self, *a, **k):
                raise RuntimeError("pgvector password=sekrit failed")

        server = create_datalens_server(_ctx(retriever=Boom()))
        out = _payload(
            await server.call_tool("search_knowledge", {"query": "x"})
        )
        assert out["ok"] is False
        assert "sekrit" not in json.dumps(out)


# ── 5. Context helpers ────────────────────────────────────────────────────────


class TestContextHelpers:
    def test_validator_for_schema_has_grounding(self):
        schema = _schema()
        validator = validator_for_schema(schema, _cfg())
        assert validator.known_columns is not None
        assert "artist" in validator.known_columns
        assert validator.foreign_keys

    def test_db_enabled_property(self):
        assert not _ctx().db_enabled
        assert _ctx(pg_config=_cfg()).db_enabled
        assert not _ctx(pg_config=_cfg(admin_dsn=None)).db_enabled
