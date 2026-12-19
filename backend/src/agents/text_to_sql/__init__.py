"""
backend/src/agents/text_to_sql/__init__.py
DataLens Stage 7 — Text-to-SQL package.

Wave 1: schema-aware question understanding.
Wave 2: LLM SQL generation and SQLGlot validation (no execution).
Wave 4: bounded SQL correction and retry loop on retryable validation errors.
"""

from backend.src.agents.text_to_sql.question_understanding import (
    SchemaAwareQuestionAnalyzer,
)
from backend.src.agents.text_to_sql.schema_context import build_schema_context
from backend.src.agents.text_to_sql.schemas import (
    JoinPath,
    QuestionUnderstandingResult,
    RelationshipEdge,
    RelevantColumn,
    RelevantTable,
    RequiredOperations,
    SQLCheckStatus,
    SQLGenerationResult,
    SQLGenerationStatus,
    SchemaSupportStatus,
)
from backend.src.agents.text_to_sql.pipeline import (
    TextToSQLPipeline,
    build_text_to_sql_pipeline,
)
from backend.src.agents.text_to_sql.schema_scope import scope_database_schema
from backend.src.agents.text_to_sql.semantic_verifier import (
    SemanticDiagnostic,
    semantic_error_summary,
    verify_semantic_sql,
)
from backend.src.agents.text_to_sql.sql_generator import (
    SQLGenerator,
    is_retryable_validation_error,
)

__all__ = [
    "SchemaAwareQuestionAnalyzer",
    "QuestionUnderstandingResult",
    "SchemaSupportStatus",
    "RequiredOperations",
    "RelevantTable",
    "RelevantColumn",
    "RelationshipEdge",
    "JoinPath",
    "SQLGenerator",
    "SemanticDiagnostic",
    "TextToSQLPipeline",
    "build_text_to_sql_pipeline",
    "is_retryable_validation_error",
    "scope_database_schema",
    "semantic_error_summary",
    "verify_semantic_sql",
    "SQLGenerationResult",
    "SQLGenerationStatus",
    "SQLCheckStatus",
    "build_schema_context",
]
