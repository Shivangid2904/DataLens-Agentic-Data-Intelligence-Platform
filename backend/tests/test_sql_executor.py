"""
backend/tests/test_sql_executor.py
DataLens Stage 5, Wave 3 — Unit Tests for SQL Executor & Limit Enforcement.
"""
from __future__ import annotations

import logging
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
import sqlglot

from backend.src.db.config import PostgresConfig
from backend.src.db.sql_executor import (
    DatabaseConnectionError,
    DatabaseQueryError,
    QueryResult,
    QueryTimeoutError,
    _enforce_limit,
    _sanitise_db_error,
    execute_query,
)
from backend.src.db.sql_validator import SQLValidator, UnsafeLimitError


def _make_cfg(*, max_rows: int = 100, timeout: int = 15) -> PostgresConfig:
    return PostgresConfig(
        admin_dsn="postgresql+asyncpg://admin:secret_pw@db:5432/datalens",
        reader_dsn="postgresql+asyncpg://datalens_reader:reader_pw@db:5432/datalens",
        pool_size=5,
        pool_recycle=1800,
        query_timeout_seconds=timeout,
        max_result_rows=max_rows,
        strict_mode=False,
        schema_cache_ttl=300,
    )


def _mock_session_factory(columns: list[str], rows: list[tuple]):
    executed_sqls: list[tuple[str, dict | None]] = []

    mock_result = MagicMock()
    mock_result.keys.return_value = columns
    mock_result.fetchmany.return_value = rows

    mock_session = AsyncMock()
    mock_tx = AsyncMock()
    mock_tx.__aenter__ = AsyncMock(return_value=mock_tx)
    mock_tx.__aexit__ = AsyncMock(return_value=False)
    mock_session.begin = MagicMock(return_value=mock_tx)

    async def _exec(stmt, params=None):
        executed_sqls.append((str(stmt), params))
        return mock_result

    mock_session.execute = AsyncMock(side_effect=_exec)

    factory_cm = AsyncMock()
    factory_cm.__aenter__ = AsyncMock(return_value=mock_session)
    factory_cm.__aexit__ = AsyncMock(return_value=False)
    factory = MagicMock(return_value=factory_cm)
    return factory, executed_sqls, mock_result


class TestEnforceLimit:
    def test_injects_limit_when_missing(self):
        ast = sqlglot.parse_one("SELECT name FROM artist", read="postgres")
        bounded, req = _enforce_limit(ast, max_rows=100)
        assert req is None
        assert "LIMIT 100" in bounded.upper()

    def test_preserves_smaller_limit(self):
        ast = sqlglot.parse_one("SELECT name FROM artist LIMIT 15", read="postgres")
        bounded, req = _enforce_limit(ast, max_rows=100)
        assert req == 15
        assert "LIMIT 15" in bounded.upper()

    def test_clamps_oversized_limit(self):
        ast = sqlglot.parse_one("SELECT name FROM artist LIMIT 5000", read="postgres")
        bounded, req = _enforce_limit(ast, max_rows=100)
        assert req == 5000
        assert "LIMIT 100" in bounded.upper()

    def test_preserves_inner_subquery_limit(self):
        ast = sqlglot.parse_one(
            "SELECT * FROM (SELECT name FROM artist LIMIT 5) sub", read="postgres"
        )
        bounded, req = _enforce_limit(ast, max_rows=100)
        assert req is None
        assert "LIMIT 5" in bounded.upper()
        assert "LIMIT 100" in bounded.upper()

    def test_rejects_limit_all(self):
        ast = sqlglot.parse_one("SELECT name FROM artist LIMIT ALL", read="postgres")
        with pytest.raises(UnsafeLimitError):
            _enforce_limit(ast, max_rows=100)


class TestExecuteQuery:
    @pytest.mark.asyncio
    async def test_transaction_order_timeout_and_fetchmany(self, caplog):
        cfg = _make_cfg(max_rows=2, timeout=12)
        validator = SQLValidator(known_tables={"artist"}, max_rows=2)
        factory, executed_sqls, mock_result = _mock_session_factory(
            ["artistid", "total"],
            [(1, Decimal("9.99")), (2, Decimal("4.50")), (3, Decimal("1.00"))],
        )

        with caplog.at_level(logging.INFO):
            res = await execute_query(
                "SELECT artistid, name FROM artist WHERE name = 'SecretBand'",
                cfg=cfg,
                validator=validator,
                session_factory=factory,
            )

        assert isinstance(res, QueryResult)
        assert res.row_count == 2
        assert res.truncated is True
        assert res.rows == [[1, 9.99], [2, 4.50]]
        mock_result.fetchmany.assert_called_once_with(3)

        # Verify exact transaction statement order
        assert executed_sqls[0][0] == "SET TRANSACTION READ ONLY"
        assert "set_config('statement_timeout'" in executed_sqls[1][0]
        assert executed_sqls[1][1] == {"timeout_ms": "12000"}
        assert "LIMIT 2" in executed_sqls[2][0].upper()

        # Verify privacy: raw SQL literals and row values do not appear in logs
        assert "SecretBand" not in caplog.text
        assert "9.99" not in caplog.text
        assert res.sql_hash in caplog.text

    @pytest.mark.asyncio
    async def test_timeout_mapped_to_query_timeout_error(self):
        cfg = _make_cfg(max_rows=10, timeout=5)
        validator = SQLValidator(known_tables={"artist"}, max_rows=10)

        class FakeCancel(Exception):
            sqlstate = "57014"

        factory_cm = AsyncMock()
        session = AsyncMock()
        tx = AsyncMock()
        tx.__aenter__ = AsyncMock(return_value=tx)
        tx.__aexit__ = AsyncMock(return_value=False)
        session.begin = MagicMock(return_value=tx)
        session.execute = AsyncMock(side_effect=[None, None, FakeCancel("canceling statement due to statement timeout")])
        factory_cm.__aenter__ = AsyncMock(return_value=session)
        factory_cm.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=factory_cm)

        with pytest.raises(QueryTimeoutError):
            await execute_query("SELECT * FROM artist", cfg=cfg, validator=validator, session_factory=factory)

    @pytest.mark.asyncio
    async def test_connection_error_mapped_to_database_connection_error(self):
        cfg = _make_cfg()
        validator = SQLValidator(known_tables={"artist"})
        factory_cm = AsyncMock()
        factory_cm.__aenter__ = AsyncMock(side_effect=OSError("connection refused"))
        factory_cm.__aexit__ = AsyncMock(return_value=False)
        factory = MagicMock(return_value=factory_cm)

        with pytest.raises(DatabaseConnectionError):
            await execute_query("SELECT * FROM artist", cfg=cfg, validator=validator, session_factory=factory)

    def test_sanitise_db_error_strips_dsn_and_literals(self):
        err = Exception(
            "FATAL: postgresql+asyncpg://datalens_reader:supersecret@db:5432/datalens "
            "failed for 'SensitiveValue' DETAIL: key (id)=(1) HINT: check logs"
        )
        cleaned = _sanitise_db_error(err)
        assert "supersecret" not in cleaned
        assert "SensitiveValue" not in cleaned
        assert "DETAIL:" not in cleaned
        assert "HINT:" not in cleaned
