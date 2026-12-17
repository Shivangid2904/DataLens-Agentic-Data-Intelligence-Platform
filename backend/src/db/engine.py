"""
backend/src/db/engine.py
DataLens Stage 5 — Async SQLAlchemy engine factory and lifecycle management

Two engines:
  admin_engine   — datalens_user, used for schema introspection and health checks
  reader_engine  — datalens_reader, used for user SQL execution (Wave 3)

Both engines are created lazily on first use and disposed during FastAPI shutdown.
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

# Module-level singletons — initialised lazily, disposed on shutdown
_admin_engine: Optional[AsyncEngine] = None
_reader_engine: Optional[AsyncEngine] = None

_admin_session_factory: Optional[async_sessionmaker[AsyncSession]] = None
_reader_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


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


def get_admin_engine(cfg: PostgresConfig) -> AsyncEngine:
    """
    Return the admin engine singleton, creating it on first call.

    Raises RuntimeError when PostgreSQL is not configured.
    """
    global _admin_engine, _admin_session_factory
    if _admin_engine is None:
        if not cfg.admin_dsn:
            raise RuntimeError(
                "Admin PostgreSQL DSN is not configured. "
                "Set DATABASE_URL or POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB."
            )
        logger.info("Creating admin engine: %s", cfg.admin_dsn_safe)
        _admin_engine = _make_engine(
            cfg.admin_dsn,
            pool_size=cfg.pool_size,
            pool_recycle=cfg.pool_recycle,
            max_overflow=5,  # allow a small burst for health/introspection
        )
        _admin_session_factory = async_sessionmaker(
            _admin_engine, expire_on_commit=False, autoflush=False
        )
    return _admin_engine


def get_reader_engine(cfg: PostgresConfig) -> AsyncEngine:
    """
    Return the reader engine singleton, creating it on first call.

    max_overflow=0 so the reader pool never exceeds pool_size connections —
    excess requests queue rather than opening unbounded connections.

    Raises RuntimeError when reader DSN is not configured.
    """
    global _reader_engine, _reader_session_factory
    if _reader_engine is None:
        if not cfg.reader_dsn:
            raise RuntimeError(
                "Reader PostgreSQL DSN is not configured. "
                "Set DATABASE_READER_URL or POSTGRES_READER_PASSWORD."
            )
        logger.info("Creating reader engine: %s", cfg.reader_dsn_safe)
        _reader_engine = _make_engine(
            cfg.reader_dsn,
            pool_size=cfg.pool_size,
            pool_recycle=cfg.pool_recycle,
            max_overflow=0,
        )
        _reader_session_factory = async_sessionmaker(
            _reader_engine, expire_on_commit=False, autoflush=False
        )
    return _reader_engine


async def dispose_engines() -> None:
    """
    Dispose both engine connection pools.  Called during FastAPI shutdown.
    Safe to call when engines were never created.
    """
    global _admin_engine, _reader_engine
    global _admin_session_factory, _reader_session_factory

    if _admin_engine is not None:
        logger.info("Disposing admin engine.")
        await _admin_engine.dispose()
        _admin_engine = None
        _admin_session_factory = None

    if _reader_engine is not None:
        logger.info("Disposing reader engine.")
        await _reader_engine.dispose()
        _reader_engine = None
        _reader_session_factory = None


async def get_admin_session(cfg: PostgresConfig) -> AsyncGenerator[AsyncSession, None]:
    """
    Async generator dependency that yields an AsyncSession on the admin engine.
    Closes the session on exit.
    """
    factory = _admin_session_factory
    if factory is None:
        get_admin_engine(cfg)          # initialise on demand
        factory = _admin_session_factory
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
