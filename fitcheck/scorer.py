"""Deterministic Python scoring engine for FitCheck.

The Gemini model classifies each requirement as 'met', 'partial', or 'missing'
and supplies an evidence quote. All verification and numeric scoring happens
here in pure Python so results are reproducible, auditable, and hallucination-safe.
"""

from __future__ import annotations

from typing import Optional

from fitcheck.schemas import (
    FitCheckExtraction,
    Importance,
    QuoteMatchType,
    QuoteVerificationResult,
    RequirementStatus,
    ScoreBreakdown,
    ScoredReport,
    VerifiedRequirement,
    WeightingMode,
)
from fitcheck.verifier import verify_quote

# Credit earned per verified status.
STATUS_CREDITS: dict[RequirementStatus, float] = {
    RequirementStatus.MET: 1.0,
    RequirementStatus.PARTIAL: 0.5,
    RequirementStatus.MISSING: 0.0,
}

# Relative weights when weighting_mode == WEIGHTED.
IMPORTANCE_WEIGHTS: dict[Importance, float] = {
    Importance.REQUIRED: 2.0,
    Importance.PREFERRED: 1.0,
}


def _weight_for(importance: Importance, mode: WeightingMode) -> float:
    if mode == WeightingMode.EQUAL:
        return 1.0
    return IMPORTANCE_WEIGHTS[importance]


def _subset_score(items: list[VerifiedRequirement]) -> Optional[float]:
    if not items:
        return None
    total_w = sum(item.weight for item in items)
    if total_w == 0:
        return None
    earned_w = sum(item.weight * item.credit for item in items)
    return round((earned_w / total_w) * 100.0, 1)


def calculate_score(
    extraction: FitCheckExtraction,
    resume_text: str,
    model_name: str = "unknown",
    weighting_mode: WeightingMode = WeightingMode.WEIGHTED,
    strict_verification: bool = True,
) -> ScoredReport:
    """Verify every quote against `resume_text` and compute scores in Python.

    Args:
        extraction: Pydantic-validated output from Gemini.
        resume_text: Raw extracted resume text used to verify quotes.
        model_name: Identifier of the Gemini model that produced `extraction`.
        weighting_mode: WEIGHTED (required=2x, preferred=1x) or EQUAL (all=1x).
        strict_verification: If True, any 'met' or 'partial' requirement whose
            evidence quote is missing or NOT found in the resume is downgraded
            to 'missing' (0.0 credit).

    Returns:
        A fully verified and scored `ScoredReport`.
    """
    verified_items: list[VerifiedRequirement] = []

    met_count = 0
    partial_count = 0
    missing_count = 0
    claimed_non_missing = 0
    verified_quote_count = 0
    unverified_quote_count = 0
    downgraded_count = 0

    for req in extraction.requirements:
        claimed = req.status
        is_non_missing_claim = claimed != RequirementStatus.MISSING

        if is_non_missing_claim:
            claimed_non_missing += 1
            verification = verify_quote(req.evidence_quote, resume_text)
            if verification.verified:
                verified_quote_count += 1
            else:
                unverified_quote_count += 1
        else:
            if req.evidence_quote:
                # If the model still supplied a quote for a missing item, verify it honestly.
                verification = verify_quote(req.evidence_quote, resume_text)
            else:
                verification = QuoteVerificationResult(
                    verified=True,
                    match_type=QuoteMatchType.NO_QUOTE,
                    matched_snippet=None,
                    note="Requirement marked missing; no evidence quote expected.",
                )

        if is_non_missing_claim and not verification.verified and strict_verification:
            effective_status = RequirementStatus.MISSING
            downgraded = True
            downgraded_count += 1
        else:
            effective_status = claimed
            downgraded = False

        if effective_status == RequirementStatus.MET:
            met_count += 1
        elif effective_status == RequirementStatus.PARTIAL:
            partial_count += 1
        else:
            missing_count += 1

        weight = _weight_for(req.importance, weighting_mode)
        credit = STATUS_CREDITS[effective_status]

        verified_items.append(
            VerifiedRequirement(
                requirement=req.requirement,
                category=req.category,
                importance=req.importance,
                claimed_status=claimed,
                verified_status=effective_status,
                downgraded=downgraded,
                evidence_quote=req.evidence_quote,
                verification=verification,
                reasoning=req.reasoning,
                weight=weight,
                credit=credit,
            )
        )

    total_weight = sum(item.weight for item in verified_items)
    earned_weight = sum(item.weight * item.credit for item in verified_items)
    overall_score = round((earned_weight / total_weight) * 100.0, 1) if total_weight > 0 else 0.0

    required_items = [i for i in verified_items if i.importance == Importance.REQUIRED]
    preferred_items = [i for i in verified_items if i.importance == Importance.PREFERRED]

    quote_verification_rate = (
        round((verified_quote_count / claimed_non_missing) * 100.0, 1)
        if claimed_non_missing > 0
        else 100.0
    )

    breakdown = ScoreBreakdown(
        total_requirements=len(verified_items),
        met_count=met_count,
        partial_count=partial_count,
        missing_count=missing_count,
        claimed_non_missing_count=claimed_non_missing,
        verified_quote_count=verified_quote_count,
        unverified_quote_count=unverified_quote_count,
        downgraded_count=downgraded_count,
        overall_score=overall_score,
        required_score=_subset_score(required_items),
        preferred_score=_subset_score(preferred_items),
        quote_verification_rate=quote_verification_rate,
        total_weight=round(total_weight, 2),
        earned_weight=round(earned_weight, 2),
    )

    return ScoredReport(
        role_title=extraction.role_title,
        summary=extraction.summary,
        model_name=model_name,
        weighting_mode=weighting_mode,
        strict_verification=strict_verification,
        scores=breakdown,
        requirements=verified_items,
    )
