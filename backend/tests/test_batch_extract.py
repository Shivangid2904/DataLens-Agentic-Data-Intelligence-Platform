"""
Week 5 Task B — Tests for scripts/batch_extract.py

Covers:
  1. Successful extraction and persistence.
  2. Already-extracted document is skipped.
  3. Duplicate registration is prevented (idempotent upsert).
  4. One paper failure does not stop the remaining batch (fault isolation).
  5. Missing PDF is reported cleanly without crash.
  6. Invalid extraction output is handled gracefully.
  7. Provenance span counts and metric counts are reported correctly.
  8. Re-running the batch does not duplicate successful records.
  9. Database records remain intact after batch operations.

All tests execute in temporary isolated directories with temporary SQLite databases
and mocked LLM / Ollama calls.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from scripts.batch_extract import (
    BatchExtractionResult,
    backup_database,
    check_ollama_model,
    get_db_counts,
    load_corpus_manifest,
    run_batch_extraction,
)
from backend.src.extraction.schemas import (
    ExtractedField,
    MetricResult,
    PaperExtraction,
    ProvenanceSpan,
)
from backend.src.storage.db import SQLiteManager


# ── Helpers & Fixtures ────────────────────────────────────────────────────────

def create_mock_extraction(paper_id: str, title: str = "Test Title") -> PaperExtraction:
    """Create a valid PaperExtraction object with known provenance spans."""
    return PaperExtraction(
        paper_id=paper_id,
        title=ExtractedField(
            value=title,
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=1, verbatim_quote="Verbatim Title Quote")],
        ),
        authors=ExtractedField(
            value="Author One, Author Two",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=1, verbatim_quote="By Author One and Author Two")],
        ),
        year=ExtractedField(
            value="2025",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=1, verbatim_quote="Published in 2025")],
        ),
        research_objective=ExtractedField(
            value="Objective text",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=2, verbatim_quote="We aim to study...")],
        ),
        proposed_methodology=ExtractedField(
            value="Methodology text",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=2, verbatim_quote="Using deep learning...")],
        ),
        dataset_used=ExtractedField(
            value="Dataset text",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=3, verbatim_quote="Tested on Pothole600")],
        ),
        hardware_or_sensors=ExtractedField(
            value="Sensors text",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=3, verbatim_quote="Equipped with LiDAR")],
        ),
        acknowledged_limitations=ExtractedField(
            value="Limitations text",
            is_stated=True,
            provenance=[ProvenanceSpan(page_number=5, verbatim_quote="Limited to daylight")],
        ),
        quantitative_findings=[
            MetricResult(
                metric_name="mAP@0.5",
                value="85.4%",
                dataset="Pothole600",
                provenance=ProvenanceSpan(page_number=4, verbatim_quote="achieved 85.4% mAP"),
            )
        ],
    )


@pytest.fixture
def mock_corpus_env(tmp_path: Path):
    """
    Creates an isolated mock corpus environment:
    - manifest JSON
    - 2 small dummy PDF files (with valid PDF headers)
    - isolated DB path
    """
    papers_dir = tmp_path / "data" / "papers"
    papers_dir.mkdir(parents=True)

    # Create dummy PDF 1
    pdf1 = papers_dir / "paper1.pdf"
    # Write minimal valid PDF bytes
    pdf1.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n4 0 obj\n<< /Length 40 >>\nstream\nBT /F1 12 Tf 100 700 Td (Test text) Tj ET\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000179 00000 n \ntrailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n268\n%%EOF")

    # Create dummy PDF 2
    pdf2 = papers_dir / "paper2.pdf"
    pdf2.write_bytes(b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n4 0 obj\n<< /Length 40 >>\nstream\nBT /F1 12 Tf 100 700 Td (Other text) Tj ET\nendstream\nendobj\nxref\n0 5\n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000179 00000 n \ntrailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n268\n%%EOF")

    manifest_file = tmp_path / "data" / "corpus_manifest.json"
    manifest_data = {
        "title": "Test Manifest",
        "papers": [
            {
                "document_id": "test_paper_1",
                "local_pdf_path": "data/papers/paper1.pdf",
                "title": "Paper One",
            },
            {
                "document_id": "test_paper_2",
                "local_pdf_path": "data/papers/paper2.pdf",
                "title": "Paper Two",
            },
        ],
    }
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    db_path = tmp_path / "data" / "papers.db"

    return {
        "root": tmp_path,
        "manifest": manifest_file,
        "db_path": db_path,
        "pdf1": pdf1,
        "pdf2": pdf2,
    }


# ── Tests ───────────────────────────────────────────────────────────────────

class TestBatchExtractionPipeline:

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_1_successful_extraction_and_persistence(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 1: Successful extraction and persistence of documents and provenance."""
        # Configure mock extraction
        def side_effect(chunks, paper_id, source_filename, model, max_retries):
            return create_mock_extraction(paper_id=paper_id, title=f"Extracted {source_filename}")

        mock_extract.side_effect = side_effect

        result, meta = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        assert result.total_discovered == 2
        assert result.successfully_extracted == 2
        assert result.failed == 0
        assert result.missing_files == 0

        # Verify DB counts
        db = SQLiteManager(str(mock_corpus_env["db_path"]))
        counts = get_db_counts(db)
        assert counts["documents"] == 2
        assert counts["paper_extractions"] == 2
        assert counts["field_provenance"] == 16  # 8 fields per paper * 2 papers
        assert counts["extraction_metrics"] == 2  # 1 metric per paper * 2 papers

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_2_already_extracted_document_is_skipped(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 2: Already-extracted document is skipped when not forced."""
        mock_extract.side_effect = lambda chunks, paper_id, source_filename, model, max_retries: create_mock_extraction(paper_id)

        # Run 1: Extracts both
        res1, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )
        assert res1.successfully_extracted == 2
        assert mock_extract.call_count == 2

        # Run 2: Without --force, both must be skipped
        mock_extract.reset_mock()
        res2, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
            force=False,
        )
        assert res2.successfully_extracted == 0
        assert res2.already_extracted == 2
        assert mock_extract.call_count == 0  # No LLM calls on rerun!

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_3_duplicate_registration_is_prevented(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 3: Documents are registered idempotently without primary key violations."""
        mock_extract.side_effect = lambda chunks, paper_id, source_filename, model, max_retries: create_mock_extraction(paper_id)

        # Run first time
        run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        # Run second time with force=True
        run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
            force=True,
        )

        db = SQLiteManager(str(mock_corpus_env["db_path"]))
        docs = db.get_all_documents()
        assert len(docs) == 2  # Still exactly 2 documents, not 4

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_4_one_paper_failure_does_not_stop_remaining_batch(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 4: Failure in one paper is isolated and does not abort subsequent papers."""
        # Paper 1 fails, Paper 2 succeeds
        def fail_first(chunks, paper_id, source_filename, model, max_retries):
            if "paper1" in source_filename:
                raise RuntimeError("Simulated LLM Timeout on paper 1")
            return create_mock_extraction(paper_id)

        mock_extract.side_effect = fail_first

        result, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        assert result.total_discovered == 2
        assert result.failed == 1
        assert result.successfully_extracted == 1

        db = SQLiteManager(str(mock_corpus_env["db_path"]))
        extractions = db.get_all_extractions()
        assert len(extractions) == 1  # Only paper 2 saved

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    def test_5_missing_pdf_is_reported(self, mock_ollama, mock_corpus_env):
        """Requirement 5: Missing PDF file is reported cleanly without halting execution."""
        # Delete paper 1
        mock_corpus_env["pdf1"].unlink()

        result, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        assert result.total_discovered == 2
        assert result.missing_files == 1
        assert any(r["status"] == "missing" for r in result.paper_results)

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_6_invalid_extraction_output_is_handled(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 6: Invalid/unparsable extraction output raises handled error."""
        mock_extract.side_effect = ValueError("Corrupted output schema")

        result, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        assert result.failed == 2
        assert all("ValueError" in r["message"] for r in result.paper_results)

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_7_provenance_span_counts_reported_correctly(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 7: Provenance span count totals and per-paper counts are accurate."""
        mock_extract.side_effect = lambda chunks, paper_id, source_filename, model, max_retries: create_mock_extraction(paper_id)

        result, _ = run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        # Each mock extraction has 8 field provenance spans
        assert result.total_provenance_spans == 16
        for pr in result.paper_results:
            assert pr["spans_count"] == 8
            assert pr["metrics_count"] == 1

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_8_rerunning_batch_does_not_duplicate_records(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 8: Repeated runs do not create duplicate records in any table."""
        mock_extract.side_effect = lambda chunks, paper_id, source_filename, model, max_retries: create_mock_extraction(paper_id)

        # Run 1
        run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )
        db = SQLiteManager(str(mock_corpus_env["db_path"]))
        counts1 = get_db_counts(db)

        # Run 2
        run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )
        counts2 = get_db_counts(db)

        # Counts must match exactly
        assert counts1 == counts2

    @patch("scripts.batch_extract.check_ollama_model", return_value=(True, "llama3.2"))
    @patch("scripts.batch_extract.extract_paper_structure")
    def test_9_database_records_remain_intact(self, mock_extract, mock_ollama, mock_corpus_env):
        """Requirement 9: Pre-existing database records are preserved and not destroyed."""
        db = SQLiteManager(str(mock_corpus_env["db_path"]))
        db.initialize_schema()
        # Seed pre-existing query history
        db.record_query_history(
            query="Pre-existing test query",
            answer="Pre-existing answer",
            answer_source="ollama",
            has_supporting_evidence=True,
        )

        # Pre-seed a dummy document
        db.register_document(
            document_id="pre_existing_doc",
            filename="pre_existing.pdf",
            page_count=5,
            chunk_count=10,
            char_count=500,
        )

        mock_extract.side_effect = lambda chunks, paper_id, source_filename, model, max_retries: create_mock_extraction(paper_id)

        run_batch_extraction(
            manifest_path=str(mock_corpus_env["manifest"]),
            db_path=str(mock_corpus_env["db_path"]),
            project_root=mock_corpus_env["root"],
        )

        counts = get_db_counts(db)
        # 1 pre-existing + 2 newly registered = 3 documents
        assert counts["documents"] == 3
        # Query history remains intact
        assert counts["query_history"] == 1
        history = db.get_query_history()
        assert history[0]["query"] == "Pre-existing test query"

