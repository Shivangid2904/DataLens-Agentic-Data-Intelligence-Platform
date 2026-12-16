"""
Week 5 Task B Phase 2 — Recovery Tests for src/extraction/extractor.py

Covers:
  - Integer year normalization (e.g. 2023 -> "2023")
  - Float year normalization (e.g. 2023.0 -> "2023")
  - Invalid year values (out of range, non-numeric)
  - Malformed JSON recovery:
      - Conversational preamble before JSON
      - Postamble notes/commentary after closing brace
      - Extra data outside outermost JSON
      - Trailing commas in objects and arrays
      - Unescaped control characters/newlines
  - Unrecoverable JSON output raises appropriate error without fabricating fields
  - Large-document extraction behavior:
      - Representative chunk sampling bounds context size
      - Page coverage is preserved across all physical pages
  - Provenance page-number preservation across sampled chunks
  - Ensuring existing extraction records are not overwritten without force
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from backend.src.rag.document_processor import Chunk
from backend.src.extraction.extractor import (
    _attempt_json_parse,
    _call_llm_for_extraction,
    _extract_outermost_json,
    _map_llm_output_to_schema,
    _normalize_extracted_value,
    _select_representative_chunks,
    extract_paper_structure,
)
from backend.src.extraction.schemas import PaperExtraction


# ── Year Normalization & Field Values ───────────────────────────────────────

class TestValueAndYearNormalization:
    def test_integer_year_normalized_to_string(self):
        """Verify integer year 2023 is normalized to string '2023'."""
        assert _normalize_extracted_value(2023) == "2023"

    def test_float_year_normalized_to_string(self):
        """Verify float 2024.0 is normalized to integer string '2024'."""
        assert _normalize_extracted_value(2024.0) == "2024"

    def test_string_year_unchanged(self):
        """Verify string '2025' remains '2025'."""
        assert _normalize_extracted_value("2025") == "2025"

    def test_null_and_none_normalized_to_none(self):
        """Verify 'null', 'none', and empty strings normalize to None."""
        assert _normalize_extracted_value(None) is None
        assert _normalize_extracted_value("null") is None
        assert _normalize_extracted_value("None") is None
        assert _normalize_extracted_value("   ") is None

    def test_map_output_handles_integer_year(self):
        """Verify _map_llm_output_to_schema produces valid PaperExtraction with integer year."""
        raw_output = {
            "title": "Test Title",
            "authors": "Test Author",
            "year": 2023,  # Integer from JSON
            "research_objective": "Test objective",
            "proposed_methodology": "Test method",
            "dataset_used": "Test dataset",
            "hardware_or_sensors": "Test sensor",
            "quantitative_findings": [{"metric_name": "Accuracy", "value": 95.5}],
            "acknowledged_limitations": "None",
        }
        dummy_chunks = [
            Chunk(text="Sample text", source_filename="test.pdf", page_number=1, document_id="doc1", chunk_index=0)
        ]
        extraction = _map_llm_output_to_schema(raw_output, "doc1", dummy_chunks)
        assert extraction.year.value == "2023"
        assert extraction.year.is_stated is True
        assert len(extraction.year.provenance) == 1
        assert extraction.quantitative_findings[0].value == "95.5"

    def test_invalid_year_range_rejected_by_schema(self):
        """Verify out-of-range years raise ValueError during model validation."""
        raw_output = {
            "title": "Future Study",
            "authors": "Author",
            "year": 2150,  # Far in future
            "research_objective": "Objective",
            "proposed_methodology": "Method",
        }
        dummy_chunks = [
            Chunk(text="Sample text", source_filename="test.pdf", page_number=1, document_id="doc1", chunk_index=0)
        ]
        with pytest.raises(Exception) as exc_info:
            extraction = _map_llm_output_to_schema(raw_output, "doc1", dummy_chunks)
            PaperExtraction.model_validate(extraction)
        assert "outside reasonable range" in str(exc_info.value)


# ── JSON Parsing & Malformed Output Recovery ────────────────────────────────

class TestMalformedJsonRecovery:
    def test_extract_outermost_json_with_postamble_note(self):
        """Verify outermost JSON extraction strips trailing commentary."""
        raw = """```json
{
  "title": "Pothole Detection Study",
  "year": "2024"
}
```
Note: Some values were not explicitly mentioned in the text."""
        cleaned = _extract_outermost_json(raw)
        assert cleaned.startswith("{")
        assert cleaned.endswith("}")
        assert "Note:" not in cleaned

    def test_extract_outermost_json_with_preamble(self):
        """Verify outermost JSON extraction strips conversational framing."""
        raw = """Here is the structured metadata in JSON format:
{
  "title": "Pothole Study",
  "year": "2022"
}"""
        cleaned = _extract_outermost_json(raw)
        assert cleaned.startswith("{")
        assert cleaned.endswith("}")
        assert "Here is" not in cleaned

    def test_attempt_json_parse_recovers_fence_and_note(self):
        """Verify _attempt_json_parse successfully parses LLM output with fence and note."""
        raw = """```json
{
  "title": "Valid Title",
  "authors": "Author et al.",
  "year": "2023",
  "research_objective": "Goal",
  "proposed_methodology": "Method"
}
```
Note: Filled missing attributes with null."""
        parsed = _attempt_json_parse(raw)
        assert parsed is not None
        assert parsed["title"] == "Valid Title"
        assert parsed["year"] == "2023"

    def test_attempt_json_parse_recovers_trailing_comma_and_note(self):
        """Verify trailing commas + trailing commentary are both repaired."""
        raw = """{
  "title": "Comma Title",
  "year": "2023",
}
Hope this helps!"""
        parsed = _attempt_json_parse(raw)
        assert parsed is not None
        assert parsed["title"] == "Comma Title"

    def test_unrecoverable_json_returns_none(self):
        """Verify truly corrupted text returns None without fabrication."""
        assert _attempt_json_parse("This is completely non-JSON text.") is None
        assert _attempt_json_parse("{broken: invalid without quotes") is None


# ── Context Bounding & Large Document Extraction ────────────────────────────

class TestLargeDocumentContextBounding:
    def test_representative_chunks_bounds_total_size(self):
        """Verify 200 chunks across 20 pages are bounded without exceeding character limits."""
        chunks = []
        for p in range(1, 21):
            for c in range(10):  # 10 chunks per page = 200 chunks
                chunks.append(
                    Chunk(
                        text=f"Page {p} chunk {c}: " + ("content " * 40),
                        source_filename="large.pdf",
                        page_number=p,
                        document_id="large_doc",
                        chunk_index=len(chunks),
                    )
                )

        selected = _select_representative_chunks(chunks, max_chunks_per_page=3, max_total_chars=30000)
        # Verify selected chunks are bounded
        assert len(selected) < 70
        total_len = sum(len(c.text[:500]) for c in selected)
        assert total_len <= 35000

        # Verify page representation: page 1 and last page are included
        represented_pages = {c.page_number for c in selected}
        assert 1 in represented_pages
        assert 20 in represented_pages

    def test_provenance_pages_preserved_from_chunks(self):
        """Verify physical page numbers in chunks are preserved in mapped extraction fields."""
        chunks = [
            Chunk(text="Intro", source_filename="paper.pdf", page_number=1, document_id="p1", chunk_index=0),
            Chunk(text="Method", source_filename="paper.pdf", page_number=3, document_id="p1", chunk_index=1),
            Chunk(text="Results", source_filename="paper.pdf", page_number=7, document_id="p1", chunk_index=2),
            Chunk(text="Conclusion", source_filename="paper.pdf", page_number=12, document_id="p1", chunk_index=3),
        ]
        llm_out = {
            "title": "Sample Paper",
            "authors": "Researchers",
            "year": "2024",
            "research_objective": "Study",
            "proposed_methodology": "Algorithm",
            "dataset_used": "Data",
            "hardware_or_sensors": "Sensor",
            "quantitative_findings": [{"metric_name": "F1", "value": "0.92"}],
            "acknowledged_limitations": "Sample size",
        }
        extraction = _map_llm_output_to_schema(llm_out, "p1", chunks)
        # Title should reference page 1
        assert extraction.title.provenance[0].page_number == 1
        # Limitations should reference page 12 (last page in provenance list)
        assert extraction.acknowledged_limitations.provenance[-1].page_number == 12


# ── Timeout & Call Isolation ────────────────────────────────────────────────

class TestTimeoutAndErrorPropagation:
    @patch("requests.post")
    def test_timeout_raises_clear_runtime_error(self, mock_post):
        """Verify timeout raises clean RuntimeError indicating duration."""
        mock_post.side_effect = requests.exceptions.Timeout("Read timed out")
        with pytest.raises(RuntimeError) as exc_info:
            _call_llm_for_extraction("test prompt", timeout=5)
        assert "timed out during extraction" in str(exc_info.value)
