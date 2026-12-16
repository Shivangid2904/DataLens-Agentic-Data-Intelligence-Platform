"""
tests/test_comparative_selection.py
====================================
Focused tests for Week 5 Task A Phase 2:
  - QueryRequest comparative_document_ids schema field
  - _validate_comparative_selection() helper (unit tests)
  - POST /api/query  endpoint (integration tests via TestClient)
  - POST /api/query/stream endpoint (integration tests via TestClient)

Design constraints:
  - No live Ollama calls.  LLM responses are stubbed.
  - No external network access.
  - Uses an in-memory SQLite database via a temporary SQLiteManager.
  - Existing single-paper / general QA behaviour is regression-tested.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.src.api.main import (
    HTTP_422,
    _COMPARATIVE_MAX,
    _COMPARATIVE_MIN,
    _validate_comparative_selection,
    create_app,
    _engine_holder,
)
from backend.src.api.schemas import QueryRequest
from backend.src.storage.db import SQLiteManager


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def tmp_db(tmp_path: Path) -> SQLiteManager:
    """Return a SQLiteManager backed by a fresh temporary SQLite database."""
    db_path = str(tmp_path / "test_comparative.db")
    db = SQLiteManager(db_path)
    db.initialize_schema()
    return db


@pytest.fixture()
def populated_db(tmp_db: SQLiteManager) -> SQLiteManager:
    """
    Register five test documents.
    Returns the manager so tests can retrieve IDs from it.
    """
    docs = [
        ("doc_alpha", "alpha.pdf", 10, 20, 5000),
        ("doc_beta",  "beta.pdf",  8,  16, 4000),
        ("doc_gamma", "gamma.pdf", 12, 24, 6000),
        ("doc_delta", "delta.pdf", 6,  12, 3000),
        ("doc_epsilon","epsilon.pdf",15, 30, 7500),
    ]
    for doc_id, filename, pages, chunks, chars in docs:
        tmp_db.register_document(
            document_id=doc_id,
            filename=filename,
            page_count=pages,
            chunk_count=chunks,
            char_count=chars,
        )
    return tmp_db


# IDs used across tests (match populated_db fixture)
_IDS = ["doc_alpha", "doc_beta", "doc_gamma", "doc_delta", "doc_epsilon"]
_FILENAMES = ["alpha.pdf", "beta.pdf", "gamma.pdf", "delta.pdf", "epsilon.pdf"]


# ── Minimal fake engine for endpoint tests ────────────────────────────────────

@dataclass
class _FakeChunk:
    text: str = "Relevant passage text."
    source_filename: str = "alpha.pdf"
    page_number: int = 1
    score: float = 0.75
    dense_score: float = 0.75
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    chunk_id: str = "chunk_001"


class _FakeEngine:
    """Minimal QAEngine stub returning one qualifying chunk."""

    def search_hybrid(self, query: str, k: int = 10) -> List[_FakeChunk]:
        return [_FakeChunk()]

    def search_source_aware(self, *args: Any, **kwargs: Any) -> List[_FakeChunk]:
        return [_FakeChunk()]

    def search(self, *args: Any, **kwargs: Any) -> List[_FakeChunk]:
        return [_FakeChunk()]


def _stub_answer_gen(question: str, passages: list, model: str = "llama3.2:1b"):
    """Stub LLM generator — yields one token without calling Ollama."""
    yield "Mocked answer."


# ── App / client factory ──────────────────────────────────────────────────────

@pytest.fixture()
def client(populated_db: SQLiteManager) -> Generator[TestClient, None, None]:
    """
    Create a TestClient with:
      - a temporary database (populated_db)
      - a stub QAEngine (no FAISS / SentenceTransformer)
      - a stub answer generator (no Ollama)
    """
    from backend.src.api.config import APIConfig

    cfg = APIConfig(db_path=populated_db.db_path)
    app = create_app(config=cfg)

    # Inject stub engine
    _engine_holder.set(_FakeEngine())

    with patch(
        "backend.src.rag.qa_service._default_generate_answer",
        side_effect=lambda q, p, model="llama3.2:1b": _stub_answer_gen(q, p, model),
    ):
        with TestClient(app, raise_server_exceptions=True) as tc:
            yield tc

    _engine_holder.clear()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Schema unit tests — QueryRequest.comparative_document_ids
# ═══════════════════════════════════════════════════════════════════════════════

class TestQueryRequestSchema:
    """QueryRequest pydantic schema validation."""

    def test_comparative_ids_absent_defaults_to_none(self):
        req = QueryRequest(query="What is the method?")
        assert req.comparative_document_ids is None

    def test_comparative_ids_two_valid_strings(self):
        req = QueryRequest(
            query="Compare methods.",
            comparative_document_ids=["doc_alpha", "doc_beta"],
        )
        assert req.comparative_document_ids == ["doc_alpha", "doc_beta"]

    def test_comparative_ids_five_valid_strings(self):
        req = QueryRequest(
            query="Compare all five.",
            comparative_document_ids=_IDS[:5],
        )
        assert req.comparative_document_ids == _IDS[:5]

    def test_comparative_ids_empty_string_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            QueryRequest(
                query="Compare.",
                comparative_document_ids=["doc_alpha", ""],
            )
        assert "non-empty string" in str(exc_info.value).lower()

    def test_comparative_ids_whitespace_only_rejected(self):
        with pytest.raises(ValidationError):
            QueryRequest(
                query="Compare.",
                comparative_document_ids=["doc_alpha", "   "],
            )

    def test_blank_query_still_rejected_with_comparative_ids(self):
        with pytest.raises(ValidationError):
            QueryRequest(
                query="   ",
                comparative_document_ids=["doc_alpha", "doc_beta"],
            )

    def test_model_default_preserved(self):
        req = QueryRequest(
            query="What datasets are used?",
            comparative_document_ids=["doc_alpha", "doc_beta"],
        )
        assert req.model == "llama3.2:1b"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. _validate_comparative_selection() unit tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestValidateComparativeSelection:
    """Direct unit tests for the validation helper."""

    def test_two_valid_ids_accepted(self, populated_db: SQLiteManager):
        ids, filenames = _validate_comparative_selection(
            ["doc_alpha", "doc_beta"], populated_db
        )
        assert ids == ["doc_alpha", "doc_beta"]
        assert filenames == ["alpha.pdf", "beta.pdf"]

    def test_five_valid_ids_accepted(self, populated_db: SQLiteManager):
        ids, filenames = _validate_comparative_selection(_IDS[:5], populated_db)
        assert ids == _IDS[:5]
        assert filenames == _FILENAMES[:5]

    def test_order_is_preserved(self, populated_db: SQLiteManager):
        """Input order must be preserved in both returned lists."""
        reversed_ids = list(reversed(_IDS[:3]))
        ids, filenames = _validate_comparative_selection(reversed_ids, populated_db)
        assert ids == reversed_ids
        assert filenames == ["gamma.pdf", "beta.pdf", "alpha.pdf"]

    def test_fewer_than_two_rejected(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(["doc_alpha"], populated_db)
        assert exc_info.value.status_code == HTTP_422
        assert "at least" in exc_info.value.detail.lower()
        assert str(_COMPARATIVE_MIN) in exc_info.value.detail

    def test_zero_ids_rejected(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection([], populated_db)
        assert exc_info.value.status_code == HTTP_422

    def test_more_than_five_rejected(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        # Register a 6th document
        populated_db.register_document(
            document_id="doc_zeta",
            filename="zeta.pdf",
            page_count=5,
            chunk_count=10,
            char_count=2000,
        )
        six_ids = _IDS[:5] + ["doc_zeta"]
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(six_ids, populated_db)
        assert exc_info.value.status_code == HTTP_422
        assert "at most" in exc_info.value.detail.lower()
        assert str(_COMPARATIVE_MAX) in exc_info.value.detail

    def test_duplicate_ids_rejected(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(
                ["doc_alpha", "doc_beta", "doc_alpha"], populated_db
            )
        assert exc_info.value.status_code == HTTP_422
        assert "duplicate" in exc_info.value.detail.lower()
        assert "doc_alpha" in exc_info.value.detail

    def test_duplicate_reported_with_positions(self, populated_db: SQLiteManager):
        """Error message must include the positions of the duplicate."""
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(
                ["doc_alpha", "doc_beta", "doc_beta"], populated_db
            )
        detail = exc_info.value.detail
        assert "doc_beta" in detail
        # Positions 1 and 2 (0-indexed)
        assert "1" in detail
        assert "2" in detail

    def test_unknown_id_rejected(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(
                ["doc_alpha", "nonexistent_xyz"], populated_db
            )
        assert exc_info.value.status_code == HTTP_422
        assert "nonexistent_xyz" in exc_info.value.detail
        assert "not found" in exc_info.value.detail.lower()

    def test_multiple_unknown_ids_all_reported(self, populated_db: SQLiteManager):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(
                ["doc_alpha", "unknown_a", "unknown_b"], populated_db
            )
        detail = exc_info.value.detail
        assert "unknown_a" in detail
        assert "unknown_b" in detail

    def test_id_to_filename_mapping_correct(self, populated_db: SQLiteManager):
        """Each doc_id must resolve to its exact registered filename."""
        ids = ["doc_gamma", "doc_alpha"]
        _, filenames = _validate_comparative_selection(ids, populated_db)
        assert filenames[0] == "gamma.pdf"
        assert filenames[1] == "alpha.pdf"

    def test_duplicate_check_precedes_db_lookup(self, populated_db: SQLiteManager):
        """Duplicate rejection must fire before DB lookups (even for valid IDs)."""
        from fastapi import HTTPException
        # Both IDs are valid but the first pair is a duplicate
        with pytest.raises(HTTPException) as exc_info:
            _validate_comparative_selection(
                ["doc_alpha", "doc_alpha", "doc_beta"], populated_db
            )
        # Error should mention 'duplicate', not 'not found'
        assert "duplicate" in exc_info.value.detail.lower()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. POST /api/query endpoint integration tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestQueryEndpointComparativeValidation:
    """Integration tests via TestClient for POST /api/query."""

    def _post(self, client: TestClient, payload: dict) -> Any:
        return client.post("/api/query", json=payload)

    def test_no_comparative_ids_standard_flow(self, client: TestClient):
        """Existing single-paper QA flow must be unchanged."""
        resp = self._post(client, {"query": "What is the methodology?"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["comparative_mode"] is False
        assert data["selected_document_ids"] == []

    def test_two_valid_ids_accepted(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare methods.",
                "comparative_document_ids": ["doc_alpha", "doc_beta"],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["comparative_mode"] is True
        assert data["selected_document_ids"] == ["doc_alpha", "doc_beta"]

    def test_five_valid_ids_accepted(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare all five papers.",
                "comparative_document_ids": _IDS[:5],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["comparative_mode"] is True
        assert len(data["selected_document_ids"]) == 5

    def test_one_id_returns_422(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha"],
            },
        )
        assert resp.status_code == HTTP_422
        detail = resp.json()["detail"].lower()
        assert "at least" in detail

    def test_zero_ids_returns_422(self, client: TestClient):
        resp = self._post(
            client,
            {"query": "Compare.", "comparative_document_ids": []},
        )
        assert resp.status_code == HTTP_422

    def test_six_ids_returns_422(self, client: TestClient, populated_db: SQLiteManager):
        populated_db.register_document(
            document_id="doc_zeta", filename="zeta.pdf",
            page_count=5, chunk_count=10, char_count=2000,
        )
        resp = self._post(
            client,
            {
                "query": "Compare six.",
                "comparative_document_ids": _IDS[:5] + ["doc_zeta"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "at most" in resp.json()["detail"].lower()

    def test_duplicate_ids_returns_422(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha", "doc_alpha"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "duplicate" in resp.json()["detail"].lower()

    def test_unknown_id_returns_422(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha", "DOES_NOT_EXIST"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "DOES_NOT_EXIST" in resp.json()["detail"]

    def test_selection_order_preserved_in_response(self, client: TestClient):
        ids = ["doc_gamma", "doc_alpha", "doc_beta"]
        resp = self._post(
            client,
            {"query": "Compare.", "comparative_document_ids": ids},
        )
        assert resp.status_code == 200
        assert resp.json()["selected_document_ids"] == ids

    def test_empty_string_id_rejected_by_schema(self, client: TestClient):
        resp = self._post(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha", ""],
            },
        )
        assert resp.status_code == HTTP_422

    def test_null_comparative_ids_treated_as_absent(self, client: TestClient):
        resp = self._post(
            client,
            {"query": "What sensors?", "comparative_document_ids": None},
        )
        assert resp.status_code == 200
        assert resp.json()["comparative_mode"] is False


# ═══════════════════════════════════════════════════════════════════════════════
# 4. POST /api/query/stream endpoint integration tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestStreamEndpointComparativeValidation:
    """Integration tests via TestClient for POST /api/query/stream."""

    def _post_stream(self, client: TestClient, payload: dict) -> Any:
        return client.post(
            "/api/query/stream",
            json=payload,
            headers={"Accept": "text/event-stream"},
        )

    def test_no_comparative_ids_standard_flow(self, client: TestClient):
        """Existing streaming flow must be unchanged."""
        resp = self._post_stream(client, {"query": "What is the method?"})
        assert resp.status_code == 200

    def test_two_valid_ids_stream_accepted(self, client: TestClient):
        resp = self._post_stream(
            client,
            {
                "query": "Compare methods.",
                "comparative_document_ids": ["doc_alpha", "doc_beta"],
            },
        )
        assert resp.status_code == 200

    def test_one_id_stream_returns_422(self, client: TestClient):
        resp = self._post_stream(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "at least" in resp.json()["detail"].lower()

    def test_six_ids_stream_returns_422(self, client: TestClient, populated_db: SQLiteManager):
        populated_db.register_document(
            document_id="doc_zeta", filename="zeta.pdf",
            page_count=5, chunk_count=10, char_count=2000,
        )
        resp = self._post_stream(
            client,
            {
                "query": "Compare six.",
                "comparative_document_ids": _IDS[:5] + ["doc_zeta"],
            },
        )
        assert resp.status_code == HTTP_422

    def test_duplicate_ids_stream_returns_422(self, client: TestClient):
        resp = self._post_stream(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_beta", "doc_beta"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "duplicate" in resp.json()["detail"].lower()

    def test_unknown_id_stream_returns_422(self, client: TestClient):
        resp = self._post_stream(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha", "unknown_xyz"],
            },
        )
        assert resp.status_code == HTTP_422
        assert "unknown_xyz" in resp.json()["detail"]

    def test_stream_validation_error_is_json_not_sse(self, client: TestClient):
        """
        Validation failures on the stream endpoint must return a JSON HTTP 422,
        not an SSE stream fragment, so the client can parse the error cleanly.
        """
        resp = self._post_stream(
            client,
            {
                "query": "Compare.",
                "comparative_document_ids": ["doc_alpha"],
            },
        )
        assert resp.status_code == HTTP_422
        # Must be parseable as JSON (not a raw SSE event string)
        body = resp.json()
        assert "detail" in body

    def test_five_valid_ids_stream_accepted(self, client: TestClient):
        resp = self._post_stream(
            client,
            {
                "query": "Compare all five.",
                "comparative_document_ids": _IDS[:5],
            },
        )
        assert resp.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Regression — existing tests not broken
# ═══════════════════════════════════════════════════════════════════════════════

class TestExistingBehaviourRegression:
    """Confirm that changes do not break existing non-comparative behaviour."""

    def test_query_without_comparative_ids_returns_200(self, client: TestClient):
        resp = client.post("/api/query", json={"query": "What is the dataset?"})
        assert resp.status_code == 200
        data = resp.json()
        # Legacy fields still present
        assert "query" in data
        assert "answer" in data
        assert "answer_source" in data
        assert "has_supporting_evidence" in data
        assert "verdict" in data
        # New fields default correctly
        assert data["comparative_mode"] is False
        assert data["selected_document_ids"] == []

    def test_stream_without_comparative_ids_returns_200(self, client: TestClient):
        resp = client.post("/api/query/stream", json={"query": "What sensors?"})
        assert resp.status_code == 200

    def test_blank_query_still_rejected(self, client: TestClient):
        resp = client.post("/api/query", json={"query": "   "})
        assert resp.status_code == HTTP_422

    def test_model_field_still_accepted(self, client: TestClient):
        resp = client.post(
            "/api/query",
            json={"query": "What method?", "model": "qwen2.5:7b-instruct"},
        )
        assert resp.status_code == 200

    def test_query_response_has_all_legacy_verdict_fields(self, client: TestClient):
        resp = client.post("/api/query", json={"query": "What is the hardware?"})
        verdict = resp.json()["verdict"]
        for field in [
            "sufficient", "should_abstain", "confidence", "reason",
            "top_score", "chunk_count", "scoped_chunk_count",
            "missing_entities", "unscored_chunk_count", "missing_sources", "citations",
        ]:
            assert field in verdict, f"Missing verdict field: {field}"

