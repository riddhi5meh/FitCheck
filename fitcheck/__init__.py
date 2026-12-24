"""FitCheck core package: resume-to-job-description analysis with quote verification."""

from fitcheck.schemas import (
    FitCheckExtraction,
    Importance,
    QuoteMatchType,
    QuoteVerificationResult,
    RequirementAssessment,
    RequirementStatus,
    ScoreBreakdown,
    ScoredReport,
    VerifiedRequirement,
    WeightingMode,
)
from fitcheck.scorer import calculate_score
from fitcheck.verifier import normalize_text, verify_quote

__all__ = [
    "FitCheckExtraction",
    "Importance",
    "QuoteMatchType",
    "QuoteVerificationResult",
    "RequirementAssessment",
    "RequirementStatus",
    "ScoreBreakdown",
    "ScoredReport",
    "VerifiedRequirement",
    "WeightingMode",
    "calculate_score",
    "normalize_text",
    "verify_quote",
]
