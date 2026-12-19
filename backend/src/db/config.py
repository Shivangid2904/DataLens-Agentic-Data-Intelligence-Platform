"""
backend/src/db/config.py
DataLens Stage 5 — PostgreSQL configuration

Reads all connection parameters from environment variables.
No credentials are hardcoded or logged.

Environment variables (set in .env or docker-compose.yml):
  DATABASE_URL          — full admin DSN (overrides individual POSTGRES_* vars)
  DATABASE_READER_URL   — full reader DSN (overrides individual POSTGRES_READER_* vars)
  POSTGRES_HOST         — hostname (default: postgres)
  POSTGRES_PORT         — port     (default: 5432)
  POSTGRES_DB           — database (required unless DATABASE_URL is set)
  POSTGRES_USER         — admin username
  POSTGRES_PASSWORD     — admin password
  POSTGRES_READER_USER  — reader username (default: datalens_reader)
  POSTGRES_READER_PASSWORD — reader password
  SQL_POOL_SIZE         — max connections per engine (default: 10)
  SQL_POOL_RECYCLE      — connection recycle seconds  (default: 1800)
  SQL_QUERY_TIMEOUT_SECONDS — per-query timeout       (default: 30)
  SQL_MAX_RESULT_ROWS   — absolute row cap            (default: 1000)
  SQL_STRICT_MODE       — reject system-schema refs   (default: false)
  SCHEMA_CACHE_TTL_SECONDS — schema cache lifetime    (default: 300)
  SQL_EXCLUDED_TABLES   — comma-separated table patterns excluded from the
                          Text-to-SQL business schema (default: rag_*)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _build_dsn(
    scheme: str,
    user: str | None,
    password: str | None,
    host: str,
    port: str,
    db: str | None,
) -> str | None:
    """Return a DSN string or None when required fields are absent."""
    if not (user and password and db):
        return None
    return f"{scheme}://{user}:{password}@{host}:{port}/{db}"


def _safe_dsn(dsn: str) -> str:
    """Mask the password in a DSN for logging. Never call with None."""
    try:
        # scheme://user:password@host/db  →  scheme://user:***@host/db
        at = dsn.rindex("@")
        credentials = dsn[:at]
        rest = dsn[at:]
        colon = credentials.rindex(":")
        return credentials[: colon + 1] + "***" + rest
    except (ValueError, IndexError):
        return "<dsn>"


@dataclass
class PostgresConfig:
    """
    Immutable configuration for the PostgreSQL connection layer.

    Construct with PostgresConfig.from_env() — do not instantiate directly
    unless testing.
    """

    # DSN strings — None when configuration is incomplete
    admin_dsn: str | None
    reader_dsn: str | None

    pool_size: int
    pool_recycle: int
    query_timeout_seconds: int
    max_result_rows: int
    strict_mode: bool
    schema_cache_ttl: int
    sql_excluded_tables: tuple = ()

    # Derived: True when at least the admin DSN is available
    enabled: bool = field(init=False)

    def __post_init__(self) -> None:
        self.enabled = self.admin_dsn is not None

    # ── Safe labels for logging (no passwords) ─────────────────────────────

    @property
    def admin_dsn_safe(self) -> str:
        return _safe_dsn(self.admin_dsn) if self.admin_dsn else "<not configured>"

    @property
    def reader_dsn_safe(self) -> str:
        return _safe_dsn(self.reader_dsn) if self.reader_dsn else "<not configured>"

    # ── Factory ────────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "PostgresConfig":
        """
        Build a PostgresConfig from environment variables.

        DATABASE_URL / DATABASE_READER_URL take priority over individual vars.
        When only DATABASE_URL is present, reader_dsn is None (reader role not
        configured).
        """
        host = os.getenv("POSTGRES_HOST", "postgres")
        port = os.getenv("POSTGRES_PORT", "5432")
        db   = os.getenv("POSTGRES_DB")

        # Admin DSN
        admin_dsn: str | None = os.getenv("DATABASE_URL") or _build_dsn(
            scheme="postgresql+asyncpg",
            user=os.getenv("POSTGRES_USER"),
            password=os.getenv("POSTGRES_PASSWORD"),
            host=host,
            port=port,
            db=db,
        )
        # Upgrade plain postgresql:// DSNs to the asyncpg dialect
        if admin_dsn and admin_dsn.startswith("postgresql://"):
            admin_dsn = "postgresql+asyncpg://" + admin_dsn[len("postgresql://"):]

        # Reader DSN
        reader_dsn: str | None = os.getenv("DATABASE_READER_URL") or _build_dsn(
            scheme="postgresql+asyncpg",
            user=os.getenv("POSTGRES_READER_USER", "datalens_reader"),
            password=os.getenv("POSTGRES_READER_PASSWORD"),
            host=host,
            port=port,
            db=db,
        )
        if reader_dsn and reader_dsn.startswith("postgresql://"):
            reader_dsn = "postgresql+asyncpg://" + reader_dsn[len("postgresql://"):]

        return cls(
            admin_dsn=admin_dsn,
            reader_dsn=reader_dsn,
            pool_size=int(os.getenv("SQL_POOL_SIZE", "10")),
            pool_recycle=int(os.getenv("SQL_POOL_RECYCLE", "1800")),
            query_timeout_seconds=int(os.getenv("SQL_QUERY_TIMEOUT_SECONDS", "30")),
            max_result_rows=int(os.getenv("SQL_MAX_RESULT_ROWS", "1000")),
            strict_mode=os.getenv("SQL_STRICT_MODE", "false").lower() == "true",
            schema_cache_ttl=int(os.getenv("SCHEMA_CACHE_TTL_SECONDS", "300")),
            sql_excluded_tables=tuple(
                p.strip()
                for p in os.getenv("SQL_EXCLUDED_TABLES", "rag_*").split(",")
                if p.strip()
            ),
        )
