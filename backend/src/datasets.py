"""
backend/src/datasets.py
DataLens Stage 13 — Dataset profiles for multi-database support.

A DatasetProfile is the single place where dataset-specific knowledge lives:
display metadata, corpus location, corpus-validation rules, and the
question-understanding synonym/disambiguator vocabularies. Generic pipeline
components (analyzer, generator, validator, executor, graph) receive these
values as configuration — they contain no dataset-specific conditionals.

Adding a third dataset means: a PostgresConfig env family, a corpus directory,
and a profile entry here. Nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Tuple


@dataclass(frozen=True)
class DatasetProfile:
    """Dataset-scoped configuration consumed by generic components."""

    key: str                       # canonical API identifier, e.g. "orbitiq"
    display_name: str              # human label, e.g. "OrbitIQ"
    description: str               # one-line domain description
    env_prefix: str                # PostgresConfig env family, e.g. "ORBITIQ"
    corpus_subdir: str             # subdir under data/corpus ("" = corpus root)
    default_database: str          # fallback DB name for DSN assembly

    # ── Corpus validation rules (consumed by rag.corpus.Corpus) ──────────
    schema_docs_file: str
    glossary_file: str
    examples_file: str
    expected_tables: FrozenSet[str]
    required_glossary_terms: Tuple[str, ...]
    forbidden_markers: Tuple[str, ...]
    min_examples: int
    max_examples: int

    # ── Question-understanding vocabularies ──────────────────────────────
    # Question token -> candidate schema identifier tokens. Replaces the
    # Chinook-flavoured defaults for this dataset only.
    metric_synonyms: Dict[str, FrozenSet[str]] = field(default_factory=dict)
    # Tokens that count as concrete metrics for ambiguity resolution.
    concrete_disambiguators: FrozenSet[str] = frozenset()


# ── Chinook (default dataset — preserves Stage 6/7 behaviour exactly) ────────

CHINOOK_PROFILE = DatasetProfile(
    key="chinook",
    display_name="Chinook",
    description="Music store analytics (artists, albums, tracks, invoices).",
    env_prefix="CHINOOK",
    corpus_subdir="",
    default_database="datalens",
    schema_docs_file="chinook_schema_docs.json",
    glossary_file="business_glossary.json",
    examples_file="nl_to_sql_examples.json",
    expected_tables=frozenset({
        "artist", "album", "track", "genre", "mediatype",
        "playlist", "playlisttrack", "employee", "customer",
        "invoice", "invoiceline",
    }),
    required_glossary_terms=(
        "revenue",
        "invoice total",
        "customer lifetime spend",
        "track duration",
        "employee reporting hierarchy",
    ),
    forbidden_markers=("pothole", "orbitiq"),
    min_examples=15,
    max_examples=20,
    # metric_synonyms / concrete_disambiguators intentionally empty: the
    # analyzer's built-in Chinook defaults apply (see question_understanding).
)

# ── OrbitIQ ──────────────────────────────────────────────────────────────────

ORBITIQ_PROFILE = DatasetProfile(
    key="orbitiq",
    display_name="OrbitIQ",
    description="Space mission intelligence (organizations, launch sites, missions).",
    env_prefix="ORBITIQ",
    corpus_subdir="orbitiq",
    default_database="orbitiq",
    schema_docs_file="orbitiq_schema_docs.json",
    glossary_file="orbitiq_glossary.json",
    examples_file="orbitiq_nl_to_sql_examples.json",
    expected_tables=frozenset({
        "organizations", "launch_sites", "missions", "organization_mri",
    }),
    required_glossary_terms=(
        "mission success rate",
        "mission reliability index",
        "launch volume",
        "operational longevity",
    ),
    forbidden_markers=("pothole", "chinook"),
    min_examples=15,
    max_examples=20,
    metric_synonyms={
        "mission": {"missions", "launch", "launches", "flight"},
        "missions": {"launch", "launches", "flight"},
        "launch": {"missions", "launch_datetime", "launch_year", "launch_sites"},
        "launches": {"missions", "launch_datetime", "launch_year", "launch_sites"},
        "rocket": {"rocket_model", "rocket_status"},
        "rockets": {"rocket_model", "rocket_status"},
        "company": {"organizations", "organization"},
        "companies": {"organizations", "organization"},
        "organization": {"organizations"},
        "organizations": {"organizations"},
        "agency": {"organizations"},
        "agencies": {"organizations"},
        "operator": {"organizations"},
        "success": {"is_success", "mission_status"},
        "successful": {"is_success"},
        "failure": {"is_success", "mission_status"},
        "failures": {"is_success", "mission_status"},
        "failed": {"is_success", "mission_status"},
        "reliability": {"organization_mri", "mri", "success_rate"},
        "reliable": {"organization_mri", "mri", "success_rate"},
        "mri": {"organization_mri", "mri"},
        "volume": {"total_launches", "launch_volume_score"},
        "cost": {"cost_usd_millions"},
        "site": {"launch_sites", "launch_site_id"},
        "sites": {"launch_sites", "launch_site_id"},
        "pad": {"launch_sites"},
        "country": {"country"},
        "payload": {"payload_name"},
        "satellite": {"payload_name"},
        "year": {"launch_year", "launch_datetime"},
        "decade": {"launch_decade", "launch_year"},
        "month": {"launch_month", "launch_datetime"},
        "status": {"mission_status", "rocket_status"},
        "active": {"rocket_status", "mission_status"},
        "retired": {"rocket_status"},
    },
    concrete_disambiguators=frozenset({
        "mission", "missions", "launch", "launches", "success", "successful",
        "failure", "failed", "failures", "cost", "reliability", "reliable",
        "mri", "volume", "rocket", "payload", "satellite", "site", "sites",
        "organization", "organizations", "company", "companies", "agency",
        "agencies", "decade", "year", "month", "count", "number", "many",
        "highest", "lowest", "average", "total", "top", "most", "least",
    }),
)


#: Registry of all known dataset profiles, keyed by canonical dataset id.
DATASET_PROFILES: Dict[str, DatasetProfile] = {
    CHINOOK_PROFILE.key: CHINOOK_PROFILE,
    ORBITIQ_PROFILE.key: ORBITIQ_PROFILE,
}

DEFAULT_PROFILE = CHINOOK_PROFILE


def get_profile(key: str) -> DatasetProfile:
    """Return the profile for `key`; raise KeyError for unknown datasets."""
    return DATASET_PROFILES[key]


def profile_corpus_dir(profile: DatasetProfile) -> Path:
    """Resolve the on-disk corpus directory for a profile."""
    from backend.src.rag.corpus import default_corpus_dir

    base = default_corpus_dir()
    if profile.corpus_subdir:
        return base / profile.corpus_subdir
    return base
