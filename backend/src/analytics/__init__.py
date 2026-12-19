"""DataLens Stage 10 — Analytics & visualization layer."""

from backend.src.analytics.analyzer import (
    AnalyticsResult,
    ColumnProfile,
    analyze_result,
)
from backend.src.analytics.chart_spec import (
    ChartAxis,
    ChartSpec,
    ChartType,
    DataFormat,
    select_chart_spec,
    validate_chart_spec,
)
from backend.src.analytics.result_verification import (
    ResultVerification,
    VerificationDiagnostic,
    verify_result,
)

__all__ = [
    "AnalyticsResult",
    "ChartAxis",
    "ChartSpec",
    "ChartType",
    "ColumnProfile",
    "DataFormat",
    "ResultVerification",
    "VerificationDiagnostic",
    "analyze_result",
    "select_chart_spec",
    "validate_chart_spec",
    "verify_result",
]
