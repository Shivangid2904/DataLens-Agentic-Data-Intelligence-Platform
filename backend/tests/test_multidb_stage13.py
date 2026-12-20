"""
backend/tests/test_multidb_stage13.py
DataLens Stage 13 — multi-database foundation tests.

Covers:
  - per-dataset PostgresConfig resolution (env families, no cross-DSN leak)
  - per-(role, DSN) engine registry isolation
  - dataset identifier resolution / unknown-database errors
  - OrbitIQ corpus loading, tagging and isolation from Chinook
  - dataset-scoped retriever filter merging
  - dataset-scoped question-understanding vocabularies
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.src.db.config import (
    DATASET_KEYS,
    DEFAULT_DATASET,
    PostgresConfig,
    load_database_configs,
)
from backend.src.db.engine import _engine_key, get_admin_engine, get_reader_engine
from backend.src.datasets import DATASET_PROFILES, ORBITIQ_PROFILE
from backend.src.rag.corpus import Corpus, CorpusValidationError
from backend.src.rag.scoped_retriever import DatasetScopedRetriever


# ── Config resolution ─────────────────────────────────────────────────────────

class TestDatabaseConfigs:
    def test_registry_covers_both_datasets(self):
        configs = load_database_configs()
        assert set(configs) == {"chinook", "orbitiq"}
        assert DEFAULT_DATASET == "chinook"
        assert DATASET_KEYS[0] == "chinook"

    def test_orbitiq_reads_prefixed_env(self, monkeypatch):
        for var in (
            "DATABASE_URL", "DATABASE_READER_URL",
            "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD",
            "POSTGRES_READER_PASSWORD", "ORBITIQ_ADMIN_URL",
            "ORBITIQ_READER_URL", "ORBITIQ_DB", "ORBITIQ_USER",
            "ORBITIQ_PASSWORD", "ORBITIQ_READER_USER",
            "ORBITIQ_READER_PASSWORD",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("ORBITIQ_POSTGRES_DB", "orbitiq")
        monkeypatch.setenv("ORBITIQ_POSTGRES_USER", "orb_admin")
        monkeypatch.setenv("ORBITIQ_POSTGRES_PASSWORD", "orb_pw")
        monkeypatch.setenv("ORBITIQ_POSTGRES_READER_USER", "orb_reader")
        monkeypatch.setenv("ORBITIQ_POSTGRES_READER_PASSWORD", "orb_rpw")
        monkeypatch.setenv("POSTGRES_HOST", "pg.internal")
        monkeypatch.setenv("POSTGRES_PORT", "5433")

        cfg = PostgresConfig.from_env(env_prefix="ORBITIQ", legacy=False)
        assert cfg.enabled
        assert "/orbitiq" in cfg.admin_dsn
        assert "orb_admin" in cfg.admin_dsn
        assert "pg.internal:5433" in cfg.admin_dsn
        assert "orb_reader" in cfg.reader_dsn
        assert "/orbitiq" in cfg.reader_dsn
        # Passwords never appear in the safe labels.
        assert "orb_pw" not in cfg.admin_dsn_safe
        assert "orb_rpw" not in cfg.reader_dsn_safe

    def test_orbitiq_never_inherits_chinook_dsn(self, monkeypatch):
        """legacy=False: ORBITIQ must not pick up DATABASE_URL/POSTGRES_DB."""
        for var in (
            "ORBITIQ_ADMIN_URL", "ORBITIQ_READER_URL", "ORBITIQ_DB",
            "ORBITIQ_USER", "ORBITIQ_PASSWORD", "ORBITIQ_READER_USER",
            "ORBITIQ_READER_PASSWORD",
            "ORBITIQ_POSTGRES_DB", "ORBITIQ_POSTGRES_USER",
            "ORBITIQ_POSTGRES_PASSWORD", "ORBITIQ_POSTGRES_READER_USER",
            "ORBITIQ_POSTGRES_READER_PASSWORD",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h:5432/datalens")
        monkeypatch.setenv("DATABASE_READER_URL", "postgresql://r:p@h:5432/datalens")
        monkeypatch.setenv("POSTGRES_DB", "datalens")
        monkeypatch.setenv("POSTGRES_USER", "u")
        monkeypatch.setenv("POSTGRES_PASSWORD", "p")
        monkeypatch.setenv("POSTGRES_READER_PASSWORD", "rp")

        cfg = PostgresConfig.from_env(env_prefix="ORBITIQ", legacy=False)
        # ORBITIQ_* unset → falls back to shared POSTGRES_* credentials but
        # must target the `orbitiq` database, never `datalens`.
        assert "/orbitiq" in cfg.admin_dsn
        assert "datalens" not in cfg.admin_dsn.split("/")[-1]
        assert cfg.admin_dsn != "postgresql+asyncpg://u:p@h:5432/datalens"

    def test_chinook_prefers_explicit_dsn_url(self, monkeypatch):
        monkeypatch.setenv("CHINOOK_ADMIN_URL", "postgresql://cu:cp@h:1/chinook_db")
        monkeypatch.setenv("POSTGRES_DB", "datalens")
        cfg = PostgresConfig.from_env(env_prefix="CHINOOK", legacy=True)
        assert cfg.admin_dsn.endswith("/chinook_db")


# ── Engine registry isolation ─────────────────────────────────────────────────

class TestEngineRegistry:
    def _cfg(self, db: str) -> PostgresConfig:
        return PostgresConfig(
            admin_dsn=f"postgresql+asyncpg://u:p@localhost:5432/{db}",
            reader_dsn=f"postgresql+asyncpg://r:p@localhost:5432/{db}",
            pool_size=1,
            pool_recycle=60,
            query_timeout_seconds=5,
            max_result_rows=10,
            strict_mode=False,
            schema_cache_ttl=60,
        )

    def test_different_dsns_get_different_engines(self):
        chin = self._cfg("datalens")
        orb = self._cfg("orbitiq")
        e1 = get_admin_engine(chin)
        e2 = get_admin_engine(orb)
        assert e1 is not e2
        assert _engine_key("admin", chin.admin_dsn) != _engine_key(
            "admin", orb.admin_dsn
        )

    def test_same_dsn_reuses_engine(self):
        a = self._cfg("datalens")
        b = self._cfg("datalens")
        assert get_admin_engine(a) is get_admin_engine(b)

    def test_admin_and_reader_are_distinct(self):
        cfg = self._cfg("datalens")
        assert get_admin_engine(cfg) is not get_reader_engine(cfg)


# ── Dataset identifier resolution ─────────────────────────────────────────────

class TestDatasetResolution:
    def test_profiles_registered(self):
        assert set(DATASET_PROFILES) == {"chinook", "orbitiq"}
        assert ORBITIQ_PROFILE.expected_tables == frozenset(
            {"organizations", "launch_sites", "missions", "organization_mri"}
        )

    def test_datalens_unknown_database_400(self):
        from backend.src.api.main import create_app

        app = create_app()
        client = TestClient(app)
        resp = client.post(
            "/api/datalens/query",
            json={"question": "hi", "database": "not_a_db"},
        )
        assert resp.status_code == 400
        assert resp.json()["error"] == "UnknownDatabase"

    def test_datalens_stream_unknown_database_400(self):
        from backend.src.api.main import create_app

        app = create_app()
        client = TestClient(app)
        resp = client.post(
            "/api/datalens/query/stream",
            json={"question": "hi", "database": "nope"},
        )
        assert resp.status_code == 400

    def test_db_health_unknown_database_400(self):
        from backend.src.api.main import create_app

        app = create_app()
        client = TestClient(app)
        resp = client.get("/api/db/health", params={"database": "bogus"})
        assert resp.status_code == 400

    def test_db_schema_unknown_database_400(self):
        from backend.src.api.main import create_app

        app = create_app()
        client = TestClient(app)
        resp = client.get("/api/db/schema", params={"database": "bogus"})
        assert resp.status_code == 400

    def test_db_health_default_unchanged(self):
        """No database param → legacy behaviour (503 unconfigured locally)."""
        from backend.src.api.main import create_app

        app = create_app()
        client = TestClient(app)
        resp = client.get("/api/db/health")
        # Without POSTGRES_* env the DB is unconfigured → 503, same as before.
        assert resp.status_code in (200, 503)


# ── Corpus isolation ──────────────────────────────────────────────────────────

class TestCorpusIsolation:
    def test_orbitiq_corpus_loads_and_validates(self):
        corpus = Corpus.load_dataset("orbitiq")
        assert corpus.profile.key == "orbitiq"
        assert corpus.table_coverage == frozenset(
            {"organizations", "launch_sites", "missions", "organization_mri"}
        )

    def test_orbitiq_chunks_tagged(self):
        corpus = Corpus.load_dataset("orbitiq")
        assert corpus.chunks
        assert all(c.metadata.get("dataset") == "orbitiq" for c in corpus.chunks)

    def test_chinook_chunks_tagged_and_clean(self):
        corpus = Corpus.load()
        assert all(c.metadata.get("dataset") == "chinook" for c in corpus.chunks)
        blob = " ".join(c.content.lower() for c in corpus.chunks)
        assert "orbitiq" not in blob

    def test_orbitiq_corpus_rejects_chinook_table(self):
        from backend.src.rag.schemas import TableSchemaDoc

        docs = [
            TableSchemaDoc(
                table_name="chinook_only",
                description="x",
                columns=[],
                primary_keys=["id"],
            )
        ]
        corpus = Corpus(docs, [], [], profile=ORBITIQ_PROFILE)
        with pytest.raises(CorpusValidationError) as exc:
            corpus.validate()
        assert any("non-OrbitIQ" in i for i in exc.value.issues)

    def test_scoped_retriever_merges_dataset_filter(self):
        captured = {}

        class FakeInner:
            async def search(self, query, top_k=5, **kwargs):
                captured.update(kwargs)
                return ["hit"]

        scoped = DatasetScopedRetriever(FakeInner(), "orbitiq")
        import asyncio

        asyncio.run(scoped.search("q"))
        assert captured["metadata_filter"] == {"dataset": "orbitiq"}

    def test_scoped_retriever_preserves_caller_filter(self):
        captured = {}

        class FakeInner:
            async def search(self, query, top_k=5, **kwargs):
                captured.update(kwargs)
                return ["hit"]

        scoped = DatasetScopedRetriever(FakeInner(), "chinook")
        import asyncio

        asyncio.run(
            scoped.search("q", metadata_filter={"doc_type": "glossary"})
        )
        assert captured["metadata_filter"] == {
            "dataset": "chinook",
            "doc_type": "glossary",
        }

    def test_scoped_retriever_falls_back_when_untagged(self):
        """Legacy untagged chunks: empty filtered result retries unfiltered."""
        calls = {"n": 0}

        class FakeInner:
            async def search(self, query, top_k=5, **kwargs):
                calls["n"] += 1
                mf = kwargs.get("metadata_filter")
                if mf:
                    return []
                return ["legacy-hit"]

        scoped = DatasetScopedRetriever(FakeInner(), "chinook")
        import asyncio

        result = asyncio.run(scoped.search("q"))
        assert result == ["legacy-hit"]
        assert calls["n"] == 2


# ── Question-understanding scoping ────────────────────────────────────────────

class TestAnalyzerScoping:
    def _schema(self):
        from backend.tests.test_sql_generation import _schema as make

        return make()

    def test_orbitiq_synonyms_replace_chinook_defaults(self):
        from backend.src.agents.text_to_sql.question_understanding import (
            SchemaAwareQuestionAnalyzer,
        )

        analyzer = SchemaAwareQuestionAnalyzer(
            self._schema(),
            metric_synonyms=ORBITIQ_PROFILE.metric_synonyms,
            concrete_disambiguators=ORBITIQ_PROFILE.concrete_disambiguators,
        )
        # OrbitIQ vocabulary is installed; Chinook terms are not.
        assert "launch" in analyzer._metric_synonyms
        assert "invoice" not in analyzer._metric_synonyms
        assert "mri" in analyzer._concrete_disambiguators
        assert "invoice" not in analyzer._concrete_disambiguators

    def test_default_analyzer_keeps_chinook_vocabulary(self):
        from backend.src.agents.text_to_sql.question_understanding import (
            SchemaAwareQuestionAnalyzer,
        )

        analyzer = SchemaAwareQuestionAnalyzer(self._schema())
        assert analyzer._metric_synonyms is not ORBITIQ_PROFILE.metric_synonyms
        assert "invoice" in analyzer._metric_synonyms or any(
            "invoice" in v for v in analyzer._metric_synonyms.values()
        )
