"""
backend/src/agents/text_to_sql/schemas.py
DataLens Stage 7 — Pydantic v2 models for schema-aware question understanding
(Wave 1) and LLM SQL generation (Wave 2).
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class SchemaSupportStatus(str, Enum):
    """Whether the available database schema can support the question."""

    SUPPORTED = "supported"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"


class RequiredOperations(BaseModel):
    """Structural representation of SQL operations implied by the question."""

    select: bool = True
    where: bool = False
    group_by: bool = False
    order_by: bool = False
    aggregation: bool = False
    aggregation_functions: List[str] = Field(default_factory=list)
    limit: Optional[int] = Field(default=None, ge=1)
    # Set-valued attribute questions ("which sites/countries were used")
    # ask for distinct entity tuples, not one row per underlying record.
    distinct: bool = False


class RelevantTable(BaseModel):
    """A schema table identified as relevant to the question."""

    table_name: str
    score: float = Field(ge=0.0)
    matched_terms: List[str] = Field(default_factory=list)
    is_bridge_table: bool = False
    reason: str


class RelevantColumn(BaseModel):
    """A schema column identified as relevant to the question."""

    table_name: str
    column_name: str
    data_type: str = ""
    is_primary_key: bool = False
    score: float = Field(ge=0.0)
    reason: str


class RelationshipEdge(BaseModel):
    """A foreign-key relationship between two tables."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    direction: str = "many_to_one"


class JoinPath(BaseModel):
    """An ordered multi-table join path discovered via foreign-key traversal."""

    tables: List[str]
    edges: List[RelationshipEdge] = Field(default_factory=list)
    description: str


class QuestionUnderstandingResult(BaseModel):
    """Structured output of Stage 7 Wave 1 schema-aware question understanding."""

    question: str
    relevant_tables: List[RelevantTable] = Field(default_factory=list)
    relevant_columns: List[RelevantColumn] = Field(default_factory=list)
    relationships: List[RelationshipEdge] = Field(default_factory=list)
    join_paths: List[JoinPath] = Field(default_factory=list)
    required_operations: RequiredOperations = Field(default_factory=RequiredOperations)
    detected_entities: List[str] = Field(default_factory=list)
    detected_metrics: List[str] = Field(default_factory=list)
    is_ambiguous: bool = False
    clarification_question: Optional[str] = None
    clarification_options: List[str] = Field(default_factory=list)
    support_status: SchemaSupportStatus
    reasoning_summary: str
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    # Tables whose columns may appear in the generation prompt. Defaults to
    # empty = all relevant_tables (pre-Stage-14 behaviour); the analyzer
    # fills it with the high-confidence subset so marginal tables cannot
    # leak unrelated column names into the prompt.
    context_tables: List[str] = Field(default_factory=list)


class SQLGenerationStatus(str, Enum):
    """Outcome of a SQL generation attempt. SQL is never executed in this step."""

    SUCCESS = "success"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"
    GENERATION_FAILED = "generation_failed"
    VALIDATION_FAILED = "validation_failed"


class SQLCheckStatus(str, Enum):
    """Whether generated SQL was checked by the Stage 5 SQLGlot validator."""

    VALID = "valid"
    INVALID = "invalid"
    SKIPPED = "skipped"


class SQLAttemptRecord(BaseModel):
    """Per-attempt observability record for the bounded correction loop."""

    attempt: int = Field(ge=1)
    outcome: str  # "success" | "validation_failed" | "semantic_failed" | "provider_error"
    sql: Optional[str] = None
    error_type: Optional[str] = None
    validation_error: Optional[str] = None
    diagnostics: List[str] = Field(default_factory=list)


class SQLGenerationResult(BaseModel):
    """Structured output of Stage 7 Wave 2 LLM SQL generation."""

    question: str
    generated_sql: Optional[str] = None
    status: SQLGenerationStatus
    provider: str = ""
    model: str = ""
    relevant_tables: List[str] = Field(default_factory=list)
    relevant_columns: List[str] = Field(default_factory=list)
    explanation: str
    validation_status: SQLCheckStatus
    validation_error: Optional[str] = None
    duration_ms: float = Field(ge=0)
    attempts: int = Field(ge=0)
    correction_attempted: bool = False
    attempts_log: List[SQLAttemptRecord] = Field(default_factory=list)
    semantic_warnings: List[str] = Field(default_factory=list)
