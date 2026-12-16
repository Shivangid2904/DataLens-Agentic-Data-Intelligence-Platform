"""
tests/test_comparative_synthesis.py
===================================
Tests for Week 5 Task A Phase 3:
- Comparative prompt construction and formatting
- Proper per-paper evidence grouping and citation attribution
- Extraction availability gating (abstention when an extraction is missing)
- Source-constrained retrieval (only selected sources searched)
- Required-source evidence sufficiency gating (missing source detection)
- Normal QA comparative synthesis execution
- Streaming QA comparative synthesis execution
- Non-comparative legacy QA regression behavior

Uses mocked LLM responses and temporary in-memory databases.
No live Ollama calls, no HuggingFace downloads, no external network access.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.src.api.config import APIConfig
from backend.src.api.main import _engine_holder, create_app
from backend.src.rag.citation import EvidenceVerdict
from backend.src.agents.comparative_synthesis import (
    build_comparative_context_text,
    build_comparative_prompt,
    generate_comparative_answer,
)
from backend.src.rag.qa_service import (
    QAResult,
    prepare_comparative_qa_context,
    run_qa_query,
    stream_qa_query,
)
from backend.src.storage.db import SQLiteManager


# ── Test Chunks & Engines ─────────────────────────────────────────────────────

@dataclass
class _TestChunk:
    text: str
    source_filename: str
    page_number: int = 1
    dense_score: float = 0.65
    score: float = 0.65
    chunk_id: str = "chunk_default"


class _MockComparativeEngine:
    """Mock engine that simulates source-aware search across specific papers."""

    def __init__(self, chunks_by_source: Dict[str, List[_TestChunk]]):
        self.chunks_by_source = chunks_by_source
        self.last_sources_searched: Optional[List[str]] = None

    def search_source_aware(
        self,
        query: str,
        sources: List[str],
        k_per_source: int = 4,
        mode: str = "hybrid",
        **kwargs: Any,
    ) -> List[_TestChunk]:
        self.last_sources_searched = list(sources)
        results: List[_TestChunk] = []
        for src in sources:
            matching = self.chunks_by_source.get(src, [])
            results.extend(matching[:k_per_source])
        results.sort(key=lambda c: c.dense_score, reverse=True)
        return results

    def search_hybrid(self, query: str, k: int = 10, **kwargs: Any) -> List[_TestChunk]:
        all_chunks: List[_TestChunk] = []
        for chunks in self.chunks_by_source.values():
            all_chunks.extend(chunks)
        return all_chunks[:k]


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_db(tmp_path) -> SQLiteManager:
    """Fresh temporary SQLite database with test documents registered."""
    db_path = str(tmp_path / "test_comp_synth.db")
    db = SQLiteManager(db_path)
    db.initialize_schema()

    docs = [
        ("doc_1", "paper_alpha.pdf"),
        ("doc_2", "paper_beta.pdf"),
        ("doc_3", "paper_gamma.pdf"),
    ]
    for doc_id, fn in docs:
        db.register_document(
            document_id=doc_id,
            filename=fn,
            page_count=5,
            chunk_count=10,
            char_count=2000,
        )
    return db


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Comparative Prompt Construction Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestComparativePromptConstruction:
    """Unit tests for build_comparative_context_text and build_comparative_prompt."""

    def test_build_comparative_context_groups_by_paper(self):
        chunks = [
            _TestChunk(
                text="LiDAR point cloud analysis for road surface.",
                source_filename="paper_alpha.pdf",
                page_number=3,
            ),
            _TestChunk(
                text="Stereo disparity mapping using ResNet.",
                source_filename="paper_beta.pdf",
                page_number=5,
            ),
            _TestChunk(
                text="Mobile phone camera with Kalman filter.",
                source_filename="paper_alpha.pdf",
                page_number=4,
            ),
        ]
        context = build_comparative_context_text(chunks)

        assert "=== Paper: paper_alpha.pdf ===" in context
        assert "=== Paper: paper_beta.pdf ===" in context
        assert "[paper_alpha.pdf, p. 3]" in context
        assert "[paper_alpha.pdf, p. 4]" in context
        assert "[paper_beta.pdf, p. 5]" in context
        assert "LiDAR point cloud analysis" in context
        assert "Stereo disparity mapping" in context

    def test_build_comparative_context_empty_passages(self):
        assert build_comparative_context_text([]) == ""

    def test_build_comparative_prompt_contains_all_rules_and_dimensions(self):
        chunks = [
            _TestChunk("Alpha methods.", "paper_alpha.pdf", page_number=2),
            _TestChunk("Beta methods.", "paper_beta.pdf", page_number=3),
        ]
        prompt = build_comparative_prompt(
            question="Compare the sensor configurations and performance metrics.",
            passages=chunks,
            paper_labels=["paper_alpha.pdf", "paper_beta.pdf"],
        )

        # Question and papers list
        assert "Compare the sensor configurations and performance metrics." in prompt
        assert "- paper_alpha.pdf" in prompt
        assert "- paper_beta.pdf" in prompt

        # Core instructions
        assert "EXPLICIT COMPARATIVE FOCUS" in prompt
        assert "STRICT PAPER ATTRIBUTION" in prompt
        assert "SIMILARITIES AND DIFFERENCES" in prompt
        assert "EVIDENCE-BOUNDED & EXPLICIT GAPS" in prompt
        assert "NO CROSS-PAPER CONTAMINATION" in prompt
        assert "CALIBRATED ABSTENTION" in prompt
        assert "TAILORED STRUCTURE" in prompt
        assert "[paper.pdf, p. 4]" in prompt  # citation example


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Extraction Availability Gating Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestExtractionAvailabilityGating:
    """Verifies that queries abstain if any selected document lacks an extraction."""

    def test_abstains_when_selected_paper_has_no_extraction(self, mock_db: SQLiteManager):
        # doc_1 has extraction, doc_2 does NOT
        engine = _MockComparativeEngine({})
        with patch.object(mock_db, "extraction_exists", side_effect=lambda doc_id: doc_id == "doc_1"):
            result = run_qa_query(
                query="Compare pothole detection methods.",
                engine=engine,
                comparative_document_ids=["doc_1", "doc_2"],
                comparative_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
                db=mock_db,
            )

        assert result.answer_source == "abstention"
        assert result.has_supporting_evidence is False
        assert result.verdict.should_abstain is True
        assert "lack structured extraction" in result.verdict.reason.lower()
        assert "paper_beta.pdf" in result.verdict.reason
        assert result.comparative_mode is True
        assert result.selected_document_ids == ["doc_1", "doc_2"]

    def test_streaming_abstains_when_extraction_missing(self, mock_db: SQLiteManager):
        engine = _MockComparativeEngine({})
        with patch.object(mock_db, "extraction_exists", side_effect=lambda doc_id: False):
            events = list(
                stream_qa_query(
                    query="Compare methodologies.",
                    engine=engine,
                    comparative_document_ids=["doc_1", "doc_2"],
                    comparative_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
                    db=mock_db,
                )
            )

        event_types = [e[0] for e in events]
        assert event_types == ["metadata", "final", "done"]
        final_payload = next(e[1] for e in events if e[0] == "final")
        assert final_payload["completion_status"] == "abstention"
        assert final_payload["has_supporting_evidence"] is False
        assert "lack structured extraction" in final_payload["verdict"]["reason"].lower()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Source-Constrained Retrieval & Coverage Gating Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestSourceConstrainedRetrieval:
    """Verifies that retrieval is strictly bounded to the selected documents."""

    def test_search_source_aware_called_with_selected_only(self):
        chunks_by_source = {
            "paper_alpha.pdf": [
                _TestChunk("Alpha methods and sensors.", "paper_alpha.pdf", dense_score=0.70)
            ],
            "paper_beta.pdf": [
                _TestChunk("Beta methods and sensors.", "paper_beta.pdf", dense_score=0.72)
            ],
            "paper_gamma.pdf": [
                _TestChunk("Gamma methods unselected.", "paper_gamma.pdf", dense_score=0.99)
            ],
        }
        engine = _MockComparativeEngine(chunks_by_source)

        ctx = prepare_comparative_qa_context(
            query="methods and sensors",
            engine=engine,
            selected_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
            k_per_source=4,
        )

        assert engine.last_sources_searched == ["paper_alpha.pdf", "paper_beta.pdf"]
        sources_in_results = {c.source_filename for c in ctx.results}
        assert "paper_gamma.pdf" not in sources_in_results
        assert ctx.has_supporting_evidence is True

    def test_abstains_when_one_selected_paper_lacks_relevant_evidence(self):
        """
        Paper Alpha has strong evidence, but Paper Beta has 0 qualifying chunks.
        Multi-paper comparative synthesis MUST abstain and report the missing source.
        """
        chunks_by_source = {
            "paper_alpha.pdf": [
                _TestChunk("Alpha provides LiDAR sensor evidence.", "paper_alpha.pdf", dense_score=0.75)
            ],
            "paper_beta.pdf": [
                _TestChunk("Completely unrelated text with zero overlap.", "paper_beta.pdf", dense_score=0.10)
            ],
        }
        engine = _MockComparativeEngine(chunks_by_source)

        ctx = prepare_comparative_qa_context(
            query="sensor evidence",
            engine=engine,
            selected_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
        )

        assert ctx.has_supporting_evidence is False
        assert ctx.verdict.should_abstain is True
        assert "paper_beta.pdf" in ctx.verdict.missing_sources
        assert "paper_beta.pdf" in ctx.verdict.reason


# ═══════════════════════════════════════════════════════════════════════════════
# 4. End-to-End Comparative Synthesis Execution Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestComparativeExecutionFlow:
    """Verifies complete synthesis pipeline with mocked LLM generation."""

    def test_run_qa_query_comparative_success(self, mock_db: SQLiteManager):
        chunks_by_source = {
            "paper_alpha.pdf": [
                _TestChunk("Alpha uses LiDAR point clouds with 94% precision.", "paper_alpha.pdf", dense_score=0.75)
            ],
            "paper_beta.pdf": [
                _TestChunk("Beta uses binocular stereo vision with 91% precision.", "paper_beta.pdf", dense_score=0.72)
            ],
        }
        engine = _MockComparativeEngine(chunks_by_source)

        # Mock generator capturing prompt
        captured_prompt = []

        def _mock_gen(question: str, passages: list, model: str = "llama3.2:1b"):
            captured_prompt.append(build_comparative_prompt(question, passages))
            yield "Alpha achieves 94% using LiDAR [paper_alpha.pdf, p. 1], while Beta achieves 91% using stereo vision [paper_beta.pdf, p. 1]."

        with patch.object(mock_db, "extraction_exists", return_value=True):
            result = run_qa_query(
                query="Compare reported precision metrics.",
                engine=engine,
                comparative_document_ids=["doc_1", "doc_2"],
                comparative_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
                answer_generator=_mock_gen,
                db=mock_db,
            )

        assert result.answer_source == "ollama"
        assert result.has_supporting_evidence is True
        assert result.comparative_mode is True
        assert result.selected_document_ids == ["doc_1", "doc_2"]
        assert "Alpha achieves 94%" in result.answer
        assert len(captured_prompt) == 1
        assert "EXPLICIT COMPARATIVE FOCUS" in captured_prompt[0]
        assert "=== Paper: paper_alpha.pdf ===" in captured_prompt[0]
        assert "=== Paper: paper_beta.pdf ===" in captured_prompt[0]

    def test_stream_qa_query_comparative_success(self, mock_db: SQLiteManager):
        chunks_by_source = {
            "paper_alpha.pdf": [
                _TestChunk("Alpha LiDAR pipeline.", "paper_alpha.pdf", dense_score=0.80)
            ],
            "paper_beta.pdf": [
                _TestChunk("Beta stereo vision pipeline.", "paper_beta.pdf", dense_score=0.82)
            ],
        }
        engine = _MockComparativeEngine(chunks_by_source)

        def _mock_gen(question: str, passages: list, model: str = "llama3.2:1b"):
            yield "Alpha: LiDAR; "
            yield "Beta: Stereo."

        with patch.object(mock_db, "extraction_exists", return_value=True):
            events = list(
                stream_qa_query(
                    query="Compare sensor pipeline.",
                    engine=engine,
                    comparative_document_ids=["doc_1", "doc_2"],
                    comparative_filenames=["paper_alpha.pdf", "paper_beta.pdf"],
                    answer_generator=_mock_gen,
                    db=mock_db,
                )
            )

        event_types = [e[0] for e in events]
        assert event_types == ["metadata", "token", "token", "final", "done"]

        meta = next(e[1] for e in events if e[0] == "metadata")
        assert meta["comparative_mode"] is True
        assert meta["selected_document_ids"] == ["doc_1", "doc_2"]

        tokens = [e[1]["token"] for e in events if e[0] == "token"]
        assert "".join(tokens) == "Alpha: LiDAR; Beta: Stereo."

        final = next(e[1] for e in events if e[0] == "final")
        assert final["completion_status"] == "complete"
        assert final["answer"] == "Alpha: LiDAR; Beta: Stereo."
        assert final["comparative_mode"] is True


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Non-Comparative QA Regression Tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestNonComparativeQARegression:
    """Verifies that non-comparative queries continue executing the standard pipeline."""

    def test_run_qa_query_standard_flow_untouched(self, mock_db: SQLiteManager):
        chunks = [
            _TestChunk("Standard corpus text on road analysis.", "single_paper.pdf", dense_score=0.70)
        ]
        engine = _MockComparativeEngine({"single_paper.pdf": chunks})

        def _mock_gen(question: str, passages: list, model: str = "llama3.2:1b"):
            yield "Standard answer."

        result = run_qa_query(
            query="road analysis text",
            engine=engine,
            answer_generator=_mock_gen,
            db=mock_db,
            # No comparative parameters supplied
        )

        assert result.answer == "Standard answer."
        assert result.comparative_mode is False
        assert result.selected_document_ids == []
        assert result.has_supporting_evidence is True

