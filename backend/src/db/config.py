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

Stage 13 — multi-database:
  Per-database overrides use a prefix, e.g. for ORBITIQ:
    ORBITIQ_ADMIN_URL / ORBITIQ_READER_URL — full DSNs (highest priority)
    ORBITIQ_DB          — database name    (default: orbitiq)
    ORBITIQ_USER / ORBITIQ_PASSWORD        — admin credentials
                                             (fall back to POSTGRES_USER/PASSWORD)
    ORBITIQ_READER_USER / ORBITIQ_READER_PASSWORD
                                           — reader credentials
                                             (fall back to POSTGRES_READER_*)
  CHINOOK_* equivalents are honoured for the Chinook dataset; when absent the
  legacy unprefixed variables above apply (full backward compatibility).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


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
    def from_env(
        cls, *, env_prefix: Optional[str] = None, legacy: bool = True
    ) -> "PostgresConfig":
        """
        Build a PostgresConfig from environment variables.

        With no arguments this preserves the original Stage 5 behaviour:
        DATABASE_URL / DATABASE_READER_URL take priority over the individual
        POSTGRES_* variables, which describe the Chinook (`datalens`)
        database.

        `env_prefix` selects a per-database variable family, e.g.
        "ORBITIQ" reads ORBITIQ_ADMIN_URL, ORBITIQ_DB, ORBITIQ_USER, …
        Credential variables fall back to the shared POSTGRES_* values so a
        single cluster role set can serve every database. `legacy=False`
        disables the unprefixed DATABASE_URL/DATABASE_READER_URL fallback —
        used for secondary databases so they can never silently inherit the
        primary DSN.
        """
        def _env(suffix: str) -> Optional[str]:
            """{PREFIX}_{suffix} then {PREFIX}_POSTGRES_{suffix}."""
            if not env_prefix:
                return None
            return os.getenv(f"{env_prefix}_{suffix}") or os.getenv(
                f"{env_prefix}_POSTGRES_{suffix}"
            )

        if env_prefix:
            # Per-database host/port/db/user/password; each falls back to the
            # shared unprefixed POSTGRES_* cluster values when unset.
            host = _env("HOST") or os.getenv("POSTGRES_HOST", "postgres")
            port = _env("PORT") or os.getenv("POSTGRES_PORT", "5432")
            db = _env("DB") or (
                os.getenv("POSTGRES_DB") if env_prefix == "CHINOOK" else None
            ) or ("orbitiq" if env_prefix == "ORBITIQ" else None)
            admin_user = _env("USER") or os.getenv("POSTGRES_USER")
            admin_password = _env("PASSWORD") or os.getenv("POSTGRES_PASSWORD")
            reader_user = (
                _env("READER_USER")
                or os.getenv("POSTGRES_READER_USER")
                or "datalens_reader"
            )
            reader_password = (
                _env("READER_PASSWORD") or os.getenv("POSTGRES_READER_PASSWORD")
            )
        else:
            host = os.getenv("POSTGRES_HOST", "postgres")
            port = os.getenv("POSTGRES_PORT", "5432")
            db = os.getenv("POSTGRES_DB")
            admin_user = os.getenv("POSTGRES_USER")
            admin_password = os.getenv("POSTGRES_PASSWORD")
            reader_user = os.getenv("POSTGRES_READER_USER") or "datalens_reader"
            reader_password = os.getenv("POSTGRES_READER_PASSWORD")

        # Admin DSN: {PREFIX}_ADMIN_URL → legacy DATABASE_URL (chinook only)
        # → assembled from admin credentials + host/port/db.
        admin_dsn: Optional[str] = _env("ADMIN_URL")
        if admin_dsn is None and legacy:
            admin_dsn = os.getenv("DATABASE_URL")
        if admin_dsn is None:
            admin_dsn = _build_dsn(
                scheme="postgresql+asyncpg",
                user=admin_user,
                password=admin_password,
                host=host,
                port=port,
                db=db,
            )
        # Upgrade plain postgresql:// DSNs to the asyncpg dialect
        if admin_dsn and admin_dsn.startswith("postgresql://"):
            admin_dsn = "postgresql+asyncpg://" + admin_dsn[len("postgresql://"):]

        # Reader DSN: {PREFIX}_READER_URL → legacy DATABASE_READER_URL
        # (chinook only) → assembled from reader credentials.
        reader_dsn: Optional[str] = _env("READER_URL")
        if reader_dsn is None and legacy:
            reader_dsn = os.getenv("DATABASE_READER_URL")
        if reader_dsn is None:
            reader_dsn = _build_dsn(
                scheme="postgresql+asyncpg",
                user=reader_user,
                password=reader_password,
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


#: Canonical dataset keys understood by the multi-database layer. The order
#: is significant: the first entry is the default dataset for backward
#: compatibility (Chinook).
DATASET_KEYS: tuple[str, ...] = ("chinook", "orbitiq")
DEFAULT_DATASET = DATASET_KEYS[0]


def load_database_configs() -> dict[str, "PostgresConfig"]:
    """
    Build one PostgresConfig per known dataset from the environment.

    Returns a dict keyed by dataset name. Every known dataset is present;
    `PostgresConfig.enabled` reports whether that dataset is configured.
    The Chinook entry honours CHINOOK_* overrides and then the legacy
    unprefixed variables; OrbitIQ reads ORBITIQ_* variables only and never
    inherits the Chinook DSN.
    """
    return {
        "chinook": PostgresConfig.from_env(env_prefix="CHINOOK", legacy=True),
        "orbitiq": PostgresConfig.from_env(env_prefix="ORBITIQ", legacy=False),
    }
