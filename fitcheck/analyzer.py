"""High-level orchestration pipeline for FitCheck."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel

from fitcheck.gemini_client import analyze_with_gemini
from fitcheck.pdf_parser import PDFSource, ParsedResume, extract_text_from_pdf
from fitcheck.schemas import FitCheckExtraction, ScoredReport, WeightingMode
from fitcheck.scorer import calculate_score


class FitCheckResult(BaseModel):
    """Combined artifacts from a full FitCheck run."""

    report: ScoredReport
    raw_extraction: FitCheckExtraction
    parsed_resume: Optional[ParsedResume] = None


def analyze_fit(
    *,
    resume_text: str,
    job_description: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    weighting_mode: WeightingMode = WeightingMode.WEIGHTED,
    strict_verification: bool = True,
) -> FitCheckResult:
    """Run Gemini extraction, deterministic quote verification, and Python scoring."""
    extraction, resolved_model = analyze_with_gemini(
        resume_text=resume_text,
        job_description=job_description,
        api_key=api_key,
        model_name=model_name,
    )
    report = calculate_score(
        extraction=extraction,
        resume_text=resume_text,
        model_name=resolved_model,
        weighting_mode=weighting_mode,
        strict_verification=strict_verification,
    )
    return FitCheckResult(report=report, raw_extraction=extraction)


def analyze_pdf_fit(
    *,
    pdf_source: PDFSource,
    job_description: str,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    weighting_mode: WeightingMode = WeightingMode.WEIGHTED,
    strict_verification: bool = True,
) -> FitCheckResult:
    """End-to-end helper: parse resume PDF, analyze with Gemini, verify, and score."""
    parsed = extract_text_from_pdf(pdf_source)
    result = analyze_fit(
        resume_text=parsed.text,
        job_description=job_description,
        api_key=api_key,
        model_name=model_name,
        weighting_mode=weighting_mode,
        strict_verification=strict_verification,
    )
    result.parsed_resume = parsed
    return result
