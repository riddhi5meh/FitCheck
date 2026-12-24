"""Pydantic schemas defining the contract between Gemini, verification, scoring, and the UI."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class RequirementStatus(str, Enum):
    """Match status for a single job requirement."""

    MET = "met"
    PARTIAL = "partial"
    MISSING = "missing"


class Importance(str, Enum):
    """Priority level extracted from the job description."""

    REQUIRED = "required"
    PREFERRED = "preferred"


class QuoteMatchType(str, Enum):
    """Outcome of verifying an evidence quote against the raw resume text."""

    EXACT = "exact"
    NORMALIZED_EXACT = "normalized_exact"
    NOT_FOUND = "not_found"
    NO_QUOTE = "no_quote"


class WeightingMode(str, Enum):
    """How requirement importance contributes to the final score."""

    WEIGHTED = "weighted"
    EQUAL = "equal"


# ---------------------------------------------------------------------------
# 1. Schemas returned directly by Gemini (structured output)
# ---------------------------------------------------------------------------


class RequirementAssessment(BaseModel):
    """A single job requirement assessed against the candidate's resume."""

    requirement: str = Field(
        min_length=1,
        description="Concise statement of one concrete requirement extracted from the job description.",
    )
    category: str = Field(
        min_length=1,
        description="Short category label, e.g. 'Technical Skill', 'Experience', 'Education', 'Domain', 'Soft Skill', or 'Tooling'.",
    )
    importance: Importance = Field(
        description="'required' for must-have qualifications, 'preferred' for nice-to-have or bonus items.",
    )
    status: RequirementStatus = Field(
        description="Match status: 'met' (clearly satisfied), 'partial' (related/incomplete evidence), or 'missing' (no evidence).",
    )
    evidence_quote: Optional[str] = Field(
        default=None,
        description=(
            "Exact verbatim substring copied character-for-character from the resume text that supports "
            "a 'met' or 'partial' status. Do NOT paraphrase or join separate sentences with '...'. "
            "Must be null when status is 'missing'."
        ),
    )
    reasoning: str = Field(
        min_length=1,
        description="One or two concise sentences explaining why the status was assigned.",
    )

    @field_validator("evidence_quote", mode="before")
    @classmethod
    def _empty_quote_to_none(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None


class FitCheckExtraction(BaseModel):
    """Top-level structured output returned by the Gemini API.

    Note: The LLM intentionally does NOT output a score. Scores are calculated
    deterministically in Python after quote verification.
    """

    role_title: Optional[str] = Field(
        default=None,
        description="Job title identified from the job description, if present.",
    )
    summary: str = Field(
        min_length=1,
        description="Brief 2-3 sentence qualitative summary of candidate fit (no numeric score).",
    )
    requirements: list[RequirementAssessment] = Field(
        default_factory=list,
        description="List of all concrete requirements extracted from the job description.",
    )


# ---------------------------------------------------------------------------
# 2. Schemas produced deterministically in Python (verification & scoring)
# ---------------------------------------------------------------------------


class QuoteVerificationResult(BaseModel):
    """Result of checking whether a quoted snippet exists inside the resume text."""

    verified: bool = Field(
        description="True if the quote exists verbatim or under typography/whitespace normalization."
    )
    match_type: QuoteMatchType
    matched_snippet: Optional[str] = Field(
        default=None,
        description="The matching substring found in the resume when verified is True.",
    )
    note: str = Field(
        description="Human-readable explanation of the verification outcome."
    )


class VerifiedRequirement(BaseModel):
    """A requirement enriched with deterministic quote verification and effective status."""

    requirement: str
    category: str
    importance: Importance
    claimed_status: RequirementStatus
    verified_status: RequirementStatus
    downgraded: bool = Field(
        description="True if claimed_status was downgraded to 'missing' due to an unverified quote."
    )
    evidence_quote: Optional[str] = None
    verification: QuoteVerificationResult
    reasoning: str
    weight: float = Field(ge=0.0)
    credit: float = Field(ge=0.0, le=1.0)


class ScoreBreakdown(BaseModel):
    """Numeric breakdown computed solely in Python."""

    total_requirements: int
    met_count: int
    partial_count: int
    missing_count: int
    claimed_non_missing_count: int
    verified_quote_count: int
    unverified_quote_count: int
    downgraded_count: int
    overall_score: float = Field(ge=0.0, le=100.0)
    required_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    preferred_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    quote_verification_rate: float = Field(
        ge=0.0,
        le=100.0,
        description="Percentage of non-missing claims backed by a quote verified in the resume.",
    )
    total_weight: float = Field(ge=0.0)
    earned_weight: float = Field(ge=0.0)


class ScoredReport(BaseModel):
    """Final FitCheck report combining extraction, quote verification, and Python scoring."""

    role_title: Optional[str] = None
    summary: str
    model_name: str
    weighting_mode: WeightingMode
    strict_verification: bool
    scores: ScoreBreakdown
    requirements: list[VerifiedRequirement]
