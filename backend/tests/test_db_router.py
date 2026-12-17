"""
backend/tests/test_db_router.py

Unit tests for /api/db/health and /api/db/schema endpoints.
Uses FastAPI TestClient with mocked PostgreSQL state — no live DB required.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.src.api.main import create_app
from backend.src.db.config import PostgresConfig
from backend.src.db.introspector import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKey,
    SchemaIntrospector,
    TableSchema,
)


def _make_cfg(enabled: bool = True) -> PostgresConfig:
    """Return a minimal PostgresConfig for testing."""
    return PostgresConfig(
        admin_dsn="postgresql+asyncpg://u:p@host:5432/db" if enabled else None,
        reader_dsn="postgresql+asyncpg://r:rp@host:5432/db" if enabled else None,
        pool_size=2,
        pool_recycle=300,
        query_timeout_seconds=5,
        max_result_rows=100,
        strict_mode=False,
        schema_cache_ttl=60,
    )


def _make_sample_schema() -> DatabaseSchema:
    return DatabaseSchema(
        tables=[
            TableSchema(
                table_name="artist",
                columns=[ColumnInfo(name="artistid", data_type="integer", is_nullable=False)],
                primary_keys=["artistid"],
                foreign_keys=[],
            )
        ]
    )


def _make_app_with_pg(enabled: bool = True, probe_connected: bool = True):
    """
    Create a test app with pg_config and introspector injected into app.state,
    bypassing the lifespan PostgreSQL probe.
    """
    app = create_app()
    cfg = _make_cfg(enabled=enabled)
    app.state.pg_config = cfg
    introspector = MagicMock(spec=SchemaIntrospector)
    introspector.introspect = AsyncMock(return_value=_make_sample_schema())
    app.state.introspector = introspector
    return app, cfg, introspector


class TestDbHealthEndpoint:
    def test_returns_503_when_pg_not_configured(self):
        app, _, _ = _make_app_with_pg(enabled=False)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/api/db/health")
        assert resp.status_code == 503

    def test_returns_200_when_connected(self):
        app, cfg, _ = _make_app_with_pg(enabled=True)
        probe_result = {
            "connected": True,
            "version": "PostgreSQL 16.0",
            "in_recovery": False,
            "error": None,
        }
        with patch(
            "backend.src.api.db_router.probe_admin_connection",
            new=AsyncMock(return_value=probe_result),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "connected"
        assert "PostgreSQL 16.0" in body["version"]
        assert "admin_dsn" in body
        # Password must not appear in response
        assert "p@" not in str(body)

    def test_returns_503_when_probe_fails(self):
        app, cfg, _ = _make_app_with_pg(enabled=True)
        probe_result = {
            "connected": False,
            "version": None,
            "in_recovery": None,
            "error": "Connection refused",
        }
        with patch(
            "backend.src.api.db_router.probe_admin_connection",
            new=AsyncMock(return_value=probe_result),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/health")
        assert resp.status_code == 503

    def test_health_response_does_not_expose_password(self):
        app, cfg, _ = _make_app_with_pg(enabled=True)
        probe_result = {"connected": True, "version": "PostgreSQL 16", "in_recovery": False, "error": None}
        with patch(
            "backend.src.api.db_router.probe_admin_connection",
            new=AsyncMock(return_value=probe_result),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/health")
        body = resp.text
        # The literal admin password used in _make_cfg is "p"
        # The DSN in the response should contain "***" not the actual password
        assert "u:p@" not in body or "***" in body


class TestDbSchemaEndpoint:
    def test_returns_503_when_pg_not_configured(self):
        app, _, _ = _make_app_with_pg(enabled=False)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.get("/api/db/schema")
        assert resp.status_code == 503

    def test_returns_schema_when_configured(self):
        app, cfg, introspector = _make_app_with_pg(enabled=True)
        with patch(
            "backend.src.api.db_router.get_admin_engine",
            return_value=MagicMock(),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/schema")
        assert resp.status_code == 200
        body = resp.json()
        assert "tables" in body
        assert any(t["table_name"] == "artist" for t in body["tables"])

    def test_schema_contains_columns(self):
        app, cfg, introspector = _make_app_with_pg(enabled=True)
        with patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/schema")
        tables = resp.json()["tables"]
        artist = next(t for t in tables if t["table_name"] == "artist")
        assert len(artist["columns"]) == 1
        assert artist["columns"][0]["name"] == "artistid"

    def test_schema_returns_503_on_introspection_error(self):
        app, cfg, introspector = _make_app_with_pg(enabled=True)
        introspector.introspect = AsyncMock(side_effect=Exception("DB error"))
        with patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/schema")
        assert resp.status_code == 503


class TestExistingEndpointsUnbroken:
    """Verify that Wave 2 changes did not break the pre-existing API surface."""

    def _client(self):
        app = create_app()
        # Provide minimal pg_config so lifespan doesn't fail
        app.state.pg_config = _make_cfg(enabled=False)
        app.state.introspector = None
        return TestClient(app, raise_server_exceptions=False)

    def test_health_still_works(self):
        with self._client() as client:
            resp = client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_readiness_still_works(self):
        with self._client() as client:
            resp = client.get("/api/readiness")
        assert resp.status_code in (200, 503)  # may be degraded but not 404/500
        body = resp.json()
        assert "status" in body


class TestDbQueryEndpoint:
    def test_returns_503_when_pg_not_configured(self):
        app, _, _ = _make_app_with_pg(enabled=False)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/api/db/query", json={"sql": "SELECT * FROM artist"})
        assert resp.status_code == 503

    def test_returns_422_on_empty_or_oversized_sql(self):
        app, _, _ = _make_app_with_pg(enabled=True)
        with TestClient(app, raise_server_exceptions=False) as client:
            r_empty = client.post("/api/db/query", json={"sql": ""})
            r_long = client.post("/api/db/query", json={"sql": "SELECT 1 " * 600})
        assert r_empty.status_code == 422
        assert r_long.status_code == 422

    def test_returns_200_with_query_result(self):
        from backend.src.db.sql_executor import QueryResult

        app, _, _ = _make_app_with_pg(enabled=True)
        fake_res = QueryResult(
            sql="SELECT artistid, name FROM artist LIMIT 100",
            columns=["artistid", "name"],
            rows=[[1, "AC/DC"]],
            row_count=1,
            truncated=False,
            execution_time_ms=4.2,
            sql_hash="abc123",
        )
        with (
            patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()),
            patch("backend.src.api.db_router.execute_query", AsyncMock(return_value=fake_res)),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post("/api/db/query", json={"sql": "SELECT artistid, name FROM artist"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["columns"] == ["artistid", "name"]
        assert body["row_count"] == 1
        assert body["sql_hash"] == "abc123"

    def test_returns_400_on_validation_error(self):
        from backend.src.db.sql_validator import DestructiveStatementError

        app, _, _ = _make_app_with_pg(enabled=True)
        with (
            patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()),
            patch(
                "backend.src.api.db_router.execute_query",
                AsyncMock(side_effect=DestructiveStatementError("Only SELECT allowed")),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post("/api/db/query", json={"sql": "DELETE FROM artist"})
        assert resp.status_code == 400
        assert resp.json()["error"] == "DestructiveStatementError"

    def test_returns_408_on_query_timeout(self):
        from backend.src.db.sql_executor import QueryTimeoutError

        app, _, _ = _make_app_with_pg(enabled=True)
        with (
            patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()),
            patch(
                "backend.src.api.db_router.execute_query",
                AsyncMock(side_effect=QueryTimeoutError("Query exceeded timeout")),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post("/api/db/query", json={"sql": "SELECT * FROM artist"})
        assert resp.status_code == 408
        assert resp.json()["error"] == "QueryTimeoutError"

    def test_malformed_json_returns_422_sanitized(self):
        app, _, _ = _make_app_with_pg(enabled=True)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/db/query",
                content="{bad json",
                headers={"Content-Type": "application/json"},
            )
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "ValidationError"
        text_body = resp.text
        for forbidden in ("/app/", "Traceback", 'File "', "postgresql://", "asyncpg"):
            assert forbidden not in text_body

    def test_missing_sql_field_returns_422_sanitized(self):
        app, _, _ = _make_app_with_pg(enabled=True)
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/api/db/query", json={})
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "ValidationError"
        assert "sql" in body["detail"].lower()
        for forbidden in ("/app/", "Traceback", 'File "'):
            assert forbidden not in resp.text

    def test_unexpected_exception_returns_500_sanitized(self):
        app, _, _ = _make_app_with_pg(enabled=True)
        with (
            patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()),
            patch(
                "backend.src.api.db_router.execute_query",
                AsyncMock(side_effect=RuntimeError("postgresql+asyncpg://u:supersecret@db/datalens boom")),
            ),
        ):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.post("/api/db/query", json={"sql": "SELECT 1"})
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "InternalServerError"
        assert "supersecret" not in resp.text
        assert "postgresql+asyncpg://" not in resp.text
        assert "/app/" not in resp.text
        assert "Traceback" not in resp.text

    def test_schema_error_returns_503_sanitized(self):
        app, _, introspector = _make_app_with_pg(enabled=True)
        introspector.introspect = AsyncMock(
            side_effect=RuntimeError("postgresql://admin:pw@db:5432/datalens failed")
        )
        with patch("backend.src.api.db_router.get_admin_engine", return_value=MagicMock()):
            with TestClient(app, raise_server_exceptions=False) as client:
                resp = client.get("/api/db/schema")
        assert resp.status_code == 503
        assert "pw" not in resp.text
        assert "postgresql://" not in resp.text
