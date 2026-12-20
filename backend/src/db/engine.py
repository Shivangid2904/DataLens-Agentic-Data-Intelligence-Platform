"""
backend/src/db/engine.py
DataLens Stage 5 — Async SQLAlchemy engine factory and lifecycle management

Two engine roles per database:
  admin_engine   — datalens_user, used for schema introspection and health checks
  reader_engine  — datalens_reader, used for user SQL execution (Wave 3)

Stage 13: engines are pooled per (role, DSN) so multiple databases (e.g.
Chinook `datalens` and OrbitIQ `orbitiq`) get fully isolated connection
pools. Engines are created lazily on first use and all are disposed during
FastAPI shutdown. Two PostgresConfigs can never silently share an engine —
the DSN is part of the registry key.

In test environments (TESTING=true) NullPool is used to prevent connection leaks
across test isolation boundaries.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from typing import Optional

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from backend.src.db.config import PostgresConfig

logger = logging.getLogger(__name__)

# Engine registry — keyed by (role, dsn) so each database/role pair gets an
# isolated pool. Lazily populated, fully disposed on shutdown.
_engines: dict[tuple[str, str], AsyncEngine] = {}
_session_factories: dict[tuple[str, str], async_sessionmaker[AsyncSession]] = {}


def _engine_key(role: str, dsn: str) -> tuple[str, str]:
    return (role, dsn)


def _use_null_pool() -> bool:
    """Return True when running under the test suite."""
    return os.getenv("TESTING", "false").lower() == "true"


def _make_engine(dsn: str, *, pool_size: int, pool_recycle: int, max_overflow: int = 0) -> AsyncEngine:
    """Create an AsyncEngine with appropriate pool configuration."""
    if _use_null_pool():
        return create_async_engine(dsn, poolclass=NullPool, echo=False)
    return create_async_engine(
        dsn,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,
        echo=False,
    )


def _get_engine(
    role: str,
    dsn: Optional[str],
    *,
    missing_dsn_error: str,
    pool_size: int,
    pool_recycle: int,
    max_overflow: int,
) -> AsyncEngine:
    """Return the pooled engine for (role, dsn), creating it on first call."""
    if not dsn:
        raise RuntimeError(missing_dsn_error)
    key = _engine_key(role, dsn)
    engine = _engines.get(key)
    if engine is None:
        logger.info("Creating %s engine: %s", role, _mask_dsn(dsn))
        engine = _make_engine(
            dsn,
            pool_size=pool_size,
            pool_recycle=pool_recycle,
            max_overflow=max_overflow,
        )
        _engines[key] = engine
        _session_factories[key] = async_sessionmaker(
            engine, expire_on_commit=False, autoflush=False
        )
    return engine


def _mask_dsn(dsn: str) -> str:
    """Mask the password in a DSN for logging."""
    try:
        at = dsn.rindex("@")
        credentials = dsn[:at]
        colon = credentials.rindex(":")
        return credentials[: colon + 1] + "***" + dsn[at:]
    except (ValueError, IndexError):
        return "<dsn>"


def get_admin_engine(cfg: PostgresConfig) -> AsyncEngine:
    """
    Return the admin engine for `cfg`'s database, creating it on first call.

    Raises RuntimeError when PostgreSQL is not configured.
    """
    return _get_engine(
        "admin",
        cfg.admin_dsn,
        missing_dsn_error=(
            "Admin PostgreSQL DSN is not configured. "
            "Set DATABASE_URL or POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB."
        ),
        pool_size=cfg.pool_size,
        pool_recycle=cfg.pool_recycle,
        max_overflow=5,  # allow a small burst for health/introspection
    )


def get_reader_engine(cfg: PostgresConfig) -> AsyncEngine:
    """
    Return the reader engine for `cfg`'s database, creating it on first call.

    max_overflow=0 so the reader pool never exceeds pool_size connections —
    excess requests queue rather than opening unbounded connections.

    Raises RuntimeError when reader DSN is not configured.
    """
    return _get_engine(
        "reader",
        cfg.reader_dsn,
        missing_dsn_error=(
            "Reader PostgreSQL DSN is not configured. "
            "Set DATABASE_READER_URL or POSTGRES_READER_PASSWORD."
        ),
        pool_size=cfg.pool_size,
        pool_recycle=cfg.pool_recycle,
        max_overflow=0,
    )


async def dispose_engines() -> None:
    """
    Dispose every pooled engine (all databases and roles).
    Called during FastAPI shutdown. Safe to call when engines were never
    created.
    """
    global _engines, _session_factories
    for key, engine in list(_engines.items()):
        logger.info("Disposing %s engine: %s", key[0], _mask_dsn(key[1]))
        await engine.dispose()
    _engines = {}
    _session_factories = {}


async def get_admin_session(cfg: PostgresConfig) -> AsyncGenerator[AsyncSession, None]:
    """
    Async generator dependency that yields an AsyncSession on the admin engine
    for `cfg`'s database. Closes the session on exit.
    """
    factory = _session_factories.get(_engine_key("admin", cfg.admin_dsn or ""))
    if factory is None:
        get_admin_engine(cfg)          # initialise on demand
        factory = _session_factories.get(_engine_key("admin", cfg.admin_dsn or ""))
    assert factory is not None
    async with factory() as session:
        yield session


async def probe_admin_connection(cfg: PostgresConfig) -> dict:
    """
    Attempt a lightweight connection probe on the admin engine.
    Returns a dict with keys: connected (bool), version (str), error (str|None).
    Never raises.
    """
    from sqlalchemy import text

    try:
        engine = get_admin_engine(cfg)
        async with engine.connect() as conn:
            row = await conn.execute(text("SELECT version(), pg_is_in_recovery()"))
            version, in_recovery = row.one()
        return {"connected": True, "version": version, "in_recovery": in_recovery, "error": None}
    except Exception as exc:
        logger.warning("PostgreSQL probe failed: %s", exc)
        return {"connected": False, "version": None, "in_recovery": None, "error": str(exc)}
