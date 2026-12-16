#!/usr/bin/env python3
"""
IntelliAsk Research — Batch Extraction Runner (Week 5, Task B)

Executes structured metadata and field-level provenance extraction across
all scientific papers defined in data/corpus_manifest.json.

Key Capabilities:
- Safe corpus manifest discovery and path validation.
- Canonical document registration and deterministic SHA-256 ID generation.
- Idempotent execution (skips already-extracted papers unless --force is set).
- Resilient per-paper fault isolation (failures do not halt the batch).
- SQLite persistence of structured PaperExtraction and FieldProvenanceSpan records.
- Structured reporting with provenance counts and exit codes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests

from backend.src.rag.document_processor import DocumentProcessor, get_nlp
from backend.src.extraction.extractor import DEFAULT_MODEL, extract_paper_structure
from backend.src.extraction.schemas import PaperExtraction
from backend.src.storage.db import SQLiteManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("batch_extract")


def check_ollama_model(model_name: str, ollama_url: str = "http://localhost:11434") -> Tuple[bool, str]:
    """
    Check if Ollama server is running and determine if model is available.
    Returns (is_available, resolved_model_name).
    """
    try:
        resp = requests.get(f"{ollama_url.rstrip('/')}/api/tags", timeout=3)
        if resp.status_code != 200:
            return False, model_name
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        
        # 1. Exact match
        if model_name in models:
            return True, model_name
        
        # 2. Tag match (e.g., llama3.2 -> llama3.2:latest)
        if f"{model_name}:latest" in models:
            return True, f"{model_name}:latest"
            
        # 3. Base prefix match (e.g., llama3.2:1b -> check llama3.2:latest)
        base = model_name.split(":")[0]
        for m in models:
            if m.startswith(base):
                return True, m
                
        return False, model_name
    except Exception as exc:
        logger.warning(f"Could not connect to Ollama at {ollama_url}: {exc}")
        return False, model_name


def backup_database(db_path: Path) -> Optional[Path]:
    """
    Create a timestamped backup copy of the SQLite database if it exists.
    Returns the backup path or None.
    """
    if not db_path.exists():
        return None
    backup_path = db_path.with_suffix(f"{db_path.suffix}.bak")
    shutil.copy2(db_path, backup_path)
    logger.info(f"Database backed up to: {backup_path}")
    return backup_path


def load_corpus_manifest(manifest_path: Path, project_root: Path) -> List[Dict[str, Any]]:
    """
    Load and validate papers list from the corpus manifest.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    papers = manifest_data.get("papers", [])
    if not isinstance(papers, list) or len(papers) == 0:
        raise ValueError(f"Corpus manifest contains no papers: {manifest_path}")

    resolved_papers = []
    for paper in papers:
        rel_pdf = paper.get("local_pdf_path", "")
        abs_pdf = project_root / rel_pdf if not Path(rel_pdf).is_absolute() else Path(rel_pdf)
        paper_copy = dict(paper)
        paper_copy["resolved_path"] = abs_pdf
        resolved_papers.append(paper_copy)

    return resolved_papers


def get_db_counts(db: SQLiteManager) -> Dict[str, int]:
    """
    Retrieve current row counts for all primary tables in the database.
    """
    conn = db.connect()
    cur = conn.cursor()
    counts = {}
    for table in ["documents", "paper_extractions", "field_provenance", "extraction_metrics", "query_history"]:
        try:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            counts[table] = cur.fetchone()[0]
        except Exception:
            counts[table] = 0
    return counts


class BatchExtractionResult:
    """Summary of batch extraction results."""

    def __init__(self):
        self.total_discovered: int = 0
        self.successfully_extracted: int = 0
        self.already_extracted: int = 0
        self.failed: int = 0
        self.missing_files: int = 0
        self.total_provenance_spans: int = 0
        self.paper_results: List[Dict[str, Any]] = []

    def add_result(
        self,
        paper_id: str,
        filename: str,
        status: str,  # "extracted" | "skipped" | "failed" | "missing"
        message: str = "",
        spans_count: int = 0,
        metrics_count: int = 0,
    ):
        if status == "extracted":
            self.successfully_extracted += 1
            self.total_provenance_spans += spans_count
        elif status == "skipped":
            self.already_extracted += 1
            self.total_provenance_spans += spans_count
        elif status == "failed":
            self.failed += 1
        elif status == "missing":
            self.missing_files += 1

        self.paper_results.append({
            "paper_id": paper_id,
            "filename": filename,
            "status": status,
            "message": message,
            "spans_count": spans_count,
            "metrics_count": metrics_count,
        })


def run_batch_extraction(
    manifest_path: str = "data/corpus_manifest.json",
    db_path: str = "data/papers.db",
    model: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
    project_root: Optional[Path] = None,
) -> Tuple[BatchExtractionResult, Dict[str, Any]]:
    """
    Execute batch extraction across all papers in the manifest.
    """
    if project_root is None:
        project_root = Path.cwd()

    manifest_file = Path(manifest_path)
    if not manifest_file.is_absolute():
        manifest_file = project_root / manifest_file

    database_file = Path(db_path)
    if not database_file.is_absolute():
        database_file = project_root / database_file

    logger.info("=" * 70)
    logger.info("IntelliAsk Research — Batch Extraction Pipeline")
    logger.info(f"Manifest: {manifest_file}")
    logger.info(f"Database: {database_file}")
    logger.info(f"Force re-extraction: {force}")
    logger.info(f"Dry run: {dry_run}")
    logger.info("=" * 70)

    # 1. Manifest Discovery
    papers = load_corpus_manifest(manifest_file, project_root)
    result = BatchExtractionResult()
    result.total_discovered = len(papers)
    logger.info(f"Discovered {len(papers)} papers in corpus manifest.")

    # 2. Database Initialization & Backup
    db = SQLiteManager(str(database_file))
    db.initialize_schema()
    initial_counts = get_db_counts(db)
    logger.info(f"Initial DB row counts: {initial_counts}")

    if not dry_run:
        backup_database(database_file)

    # 3. Model Resolution
    active_model = model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
    is_avail, resolved_model = check_ollama_model(active_model)
    if is_avail:
        logger.info(f"Ollama model verified: '{resolved_model}' (requested: '{active_model}')")
        active_model = resolved_model
    else:
        logger.warning(
            f"Ollama model '{active_model}' could not be verified online. "
            f"Extraction may fail if Ollama is not accessible on localhost:11434."
        )

    # 4. Lazy NLP Pipeline Loading
    nlp = None
    processor = DocumentProcessor()

    # 5. Process Papers
    for idx, paper in enumerate(papers, start=1):
        filename = Path(paper.get("local_pdf_path", "")).name
        pdf_path = paper.get("resolved_path")
        manifest_doc_id = paper.get("document_id", "")

        logger.info(f"[{idx}/{len(papers)}] Processing: {filename} ({manifest_doc_id})")

        # Verify PDF existence
        if not pdf_path or not pdf_path.exists():
            msg = f"PDF file does not exist at expected path: {pdf_path}"
            logger.error(f"  ❌ MISSING: {msg}")
            result.add_result(
                paper_id=manifest_doc_id,
                filename=filename,
                status="missing",
                message=msg,
            )
            continue

        try:
            # Read file bytes for deterministic ID generation & registration
            file_bytes = pdf_path.read_bytes()
            computed_doc_id = processor._compute_document_id(file_bytes, filename)

            # Lazy load spaCy NLP only when needed
            if nlp is None:
                logger.info("  Loading spaCy NLP pipeline for chunking...")
                nlp = get_nlp()

            # Process chunks
            chunks = processor.process_file(str(pdf_path), nlp)
            page_count = processor.page_count
            chunk_count = len(chunks)
            char_count = sum(len(c.text) for c in chunks)

            logger.info(
                f"  Extracted {chunk_count} chunks from {page_count} pages "
                f"({char_count} chars). Computed doc_id: {computed_doc_id}"
            )

            # Idempotent Document Registration
            if not dry_run:
                db.register_document(
                    document_id=computed_doc_id,
                    filename=filename,
                    page_count=page_count,
                    chunk_count=chunk_count,
                    char_count=char_count,
                )

            # Check Idempotency / Existing Extraction
            has_extraction = db.extraction_exists(computed_doc_id)
            if has_extraction and not force:
                existing_spans = len(db.get_all_provenance_for_document(computed_doc_id))
                existing_metrics = len(db.get_metrics_for_document(computed_doc_id))
                msg = f"Extraction already exists ({existing_spans} spans, {existing_metrics} metrics). Skipped."
                logger.info(f"  ⏩ SKIPPED: {msg}")
                result.add_result(
                    paper_id=computed_doc_id,
                    filename=filename,
                    status="skipped",
                    message=msg,
                    spans_count=existing_spans,
                    metrics_count=existing_metrics,
                )
                continue

            if dry_run:
                logger.info("  [DRY-RUN] Would extract structured metadata via LLM.")
                result.add_result(
                    paper_id=computed_doc_id,
                    filename=filename,
                    status="extracted",
                    message="Dry-run simulated extraction.",
                )
                continue

            # Execute Extraction
            logger.info(f"  🤖 Extracting structured metadata via LLM (model='{active_model}')...")
            extraction = extract_paper_structure(
                chunks=chunks,
                paper_id=computed_doc_id,
                source_filename=filename,
                model=active_model,
                max_retries=2,
            )

            # Validate against Pydantic schema
            validated = PaperExtraction.model_validate(extraction)

            # Persist to SQLite
            db.save_extraction(validated)

            # Verify persisted provenance spans and metrics
            saved_spans = db.get_all_provenance_for_document(computed_doc_id)
            saved_metrics = db.get_metrics_for_document(computed_doc_id)
            spans_count = len(saved_spans)
            metrics_count = len(saved_metrics)

            msg = f"Successfully extracted & saved ({spans_count} spans, {metrics_count} metrics)."
            logger.info(f"  ✅ SUCCESS: {msg}")
            result.add_result(
                paper_id=computed_doc_id,
                filename=filename,
                status="extracted",
                message=msg,
                spans_count=spans_count,
                metrics_count=metrics_count,
            )

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {str(exc)}"
            logger.error(f"  ❌ FAILED: {err_msg}", exc_info=False)
            result.add_result(
                paper_id=computed_doc_id if "computed_doc_id" in locals() else manifest_doc_id,
                filename=filename,
                status="failed",
                message=err_msg,
            )
            # Resilient isolation: continue to next paper!
            continue

    # 6. Final Database Counts
    final_counts = get_db_counts(db)
    meta = {
        "initial_counts": initial_counts,
        "final_counts": final_counts,
        "active_model": active_model,
    }

    # 7. Print Final Summary
    logger.info("=" * 70)
    logger.info("BATCH EXTRACTION EXECUTION SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Total Papers Discovered : {result.total_discovered}")
    logger.info(f"Successfully Extracted  : {result.successfully_extracted}")
    logger.info(f"Already Extracted (Skip): {result.already_extracted}")
    logger.info(f"Failed                  : {result.failed}")
    logger.info(f"Missing / Invalid Files : {result.missing_files}")
    logger.info(f"Total Provenance Spans  : {result.total_provenance_spans}")
    logger.info("-" * 70)
    logger.info("Per-Paper Details:")
    for pr in result.paper_results:
        status_symbol = {
            "extracted": "✅ EXTRACTED",
            "skipped": "⏩ SKIPPED",
            "failed": "❌ FAILED",
            "missing": "⚠️ MISSING",
        }.get(pr["status"], pr["status"].upper())
        logger.info(f"  [{status_symbol}] {pr['filename']} -> {pr['message']}")
    logger.info("-" * 70)
    logger.info(f"Database Counts Change: {initial_counts} -> {final_counts}")
    logger.info("=" * 70)

    return result, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="IntelliAsk Batch Extraction Runner")
    parser.add_argument(
        "--manifest",
        default="data/corpus_manifest.json",
        help="Path to corpus manifest JSON (default: data/corpus_manifest.json)",
    )
    parser.add_argument(
        "--db-path",
        default="data/papers.db",
        help="Path to SQLite database file (default: data/papers.db)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model identifier (e.g. llama3.2, llama3.2:1b, qwen2.5:3b-instruct)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction of papers that already have extraction records",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and validate manifest and PDFs without running extraction or modifying DB",
    )

    args = parser.parse_args()

    try:
        result, _ = run_batch_extraction(
            manifest_path=args.manifest,
            db_path=args.db_path,
            model=args.model,
            force=args.force,
            dry_run=args.dry_run,
        )

        if result.failed > 0 or result.missing_files > 0:
            return 1
        return 0
    except Exception as exc:
        logger.critical(f"Fatal error during batch execution: {exc}", exc_info=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
