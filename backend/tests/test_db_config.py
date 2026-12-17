"""
backend/tests/test_db_config.py
Unit tests for PostgresConfig — no live database required.
"""
from __future__ import annotations

import os
import pytest

from backend.src.db.config import PostgresConfig, _safe_dsn


class TestSafeDsn:
    def test_masks_password(self):
        dsn = "postgresql+asyncpg://user:secret@host:5432/db"
        assert "secret" not in _safe_dsn(dsn)
        assert "***" in _safe_dsn(dsn)
        assert "user" in _safe_dsn(dsn)
        assert "host" in _safe_dsn(dsn)

    def test_no_at_sign_returns_placeholder(self):
        assert _safe_dsn("not_a_dsn") == "<dsn>"


class TestPostgresConfigFromEnv:
    def _set_env(self, monkeypatch, **kwargs):
        """Helper: clear all relevant vars then set provided ones."""
        for key in [
            "DATABASE_URL", "DATABASE_READER_URL",
            "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB",
            "POSTGRES_USER", "POSTGRES_PASSWORD",
            "POSTGRES_READER_USER", "POSTGRES_READER_PASSWORD",
            "SQL_POOL_SIZE", "SQL_POOL_RECYCLE",
            "SQL_QUERY_TIMEOUT_SECONDS", "SQL_MAX_RESULT_ROWS",
            "SQL_STRICT_MODE", "SCHEMA_CACHE_TTL_SECONDS",
        ]:
            monkeypatch.delenv(key, raising=False)
        for k, v in kwargs.items():
            monkeypatch.setenv(k, v)

    def test_enabled_when_full_credentials_present(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="datalens_user",
            POSTGRES_PASSWORD="secret",
            POSTGRES_READER_PASSWORD="rsecret",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.enabled is True
        assert cfg.admin_dsn is not None
        assert "datalens_user" in cfg.admin_dsn
        assert "secret" in cfg.admin_dsn

    def test_disabled_when_password_missing(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="datalens_user",
            # no POSTGRES_PASSWORD
        )
        cfg = PostgresConfig.from_env()
        assert cfg.enabled is False
        assert cfg.admin_dsn is None

    def test_database_url_overrides_individual_vars(self, monkeypatch):
        self._set_env(
            monkeypatch,
            DATABASE_URL="postgresql+asyncpg://u:p@host:5432/mydb",
            POSTGRES_DB="ignored",
            POSTGRES_USER="ignored",
            POSTGRES_PASSWORD="ignored",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.admin_dsn == "postgresql+asyncpg://u:p@host:5432/mydb"

    def test_plain_postgresql_scheme_upgraded(self, monkeypatch):
        self._set_env(
            monkeypatch,
            DATABASE_URL="postgresql://u:p@host:5432/db",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.admin_dsn is not None
        assert cfg.admin_dsn.startswith("postgresql+asyncpg://")

    def test_reader_dsn_built_from_parts(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="admin",
            POSTGRES_PASSWORD="ap",
            POSTGRES_READER_USER="reader",
            POSTGRES_READER_PASSWORD="rp",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.reader_dsn is not None
        assert "reader" in cfg.reader_dsn

    def test_reader_dsn_none_when_password_missing(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="admin",
            POSTGRES_PASSWORD="ap",
            # no reader password
        )
        cfg = PostgresConfig.from_env()
        assert cfg.reader_dsn is None

    def test_defaults(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="p",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.pool_size == 10
        assert cfg.pool_recycle == 1800
        assert cfg.query_timeout_seconds == 30
        assert cfg.max_result_rows == 1000
        assert cfg.strict_mode is False
        assert cfg.schema_cache_ttl == 300

    def test_custom_values(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="d",
            POSTGRES_USER="u",
            POSTGRES_PASSWORD="p",
            SQL_POOL_SIZE="5",
            SQL_QUERY_TIMEOUT_SECONDS="10",
            SQL_MAX_RESULT_ROWS="500",
            SQL_STRICT_MODE="true",
            SCHEMA_CACHE_TTL_SECONDS="60",
        )
        cfg = PostgresConfig.from_env()
        assert cfg.pool_size == 5
        assert cfg.query_timeout_seconds == 10
        assert cfg.max_result_rows == 500
        assert cfg.strict_mode is True
        assert cfg.schema_cache_ttl == 60

    def test_safe_label_hides_password(self, monkeypatch):
        self._set_env(
            monkeypatch,
            POSTGRES_DB="datalens",
            POSTGRES_USER="datalens_user",
            POSTGRES_PASSWORD="supersecret",
        )
        cfg = PostgresConfig.from_env()
        assert "supersecret" not in cfg.admin_dsn_safe
        assert "***" in cfg.admin_dsn_safe

    def test_safe_label_when_not_configured(self, monkeypatch):
        self._set_env(monkeypatch)
        cfg = PostgresConfig.from_env()
        assert cfg.admin_dsn_safe == "<not configured>"
        assert cfg.reader_dsn_safe == "<not configured>"
