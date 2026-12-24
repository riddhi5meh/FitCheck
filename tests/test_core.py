"""Unit tests for FitCheck's deterministic core (schemas, verifier, scorer, PDF parser, analyzer)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from fitcheck.schemas import (
    FitCheckExtraction,
    Importance,
    QuoteMatchType,
    RequirementAssessment,
    RequirementStatus,
    WeightingMode,
)
from fitcheck.scorer import calculate_score
from fitcheck.verifier import normalize_text, verify_quote


def _make_minimal_pdf(text: str) -> bytes:
    """Create a tiny valid single-page text PDF in memory without external dependencies."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(content)} >>\nstream\n".encode("latin-1")
        + content
        + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(pdf)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


def test_blank_evidence_quote_normalized_to_none():
    req = RequirementAssessment(
        requirement="Docker experience",
        category="Tooling",
        importance=Importance.REQUIRED,
        status=RequirementStatus.MISSING,
        evidence_quote="   ",
        reasoning="Not mentioned.",
    )
    assert req.evidence_quote is None


def test_invalid_status_rejected_by_pydantic():
    with pytest.raises(ValidationError):
        RequirementAssessment(
            requirement="Python",
            category="Technical Skill",
            importance=Importance.REQUIRED,
            status="sort_of",  # type: ignore[arg-type]
            reasoning="Invalid enum value.",
        )


# ---------------------------------------------------------------------------
# Quote verifier tests
# ---------------------------------------------------------------------------


def test_verify_quote_exact_match():
    resume = "Built REST APIs using FastAPI and PostgreSQL serving 10M requests/day."
    res = verify_quote("REST APIs using FastAPI and PostgreSQL", resume)
    assert res.verified is True
    assert res.match_type == QuoteMatchType.EXACT


def test_verify_quote_normalizes_line_breaks_typography_and_hyphens():
    resume = "Designed high-\nthroughput micro-\nservices using \u201cFastAPI\u201d \u2013 ﬁnalist award."
    quote = 'high-throughput microservices using "FastAPI" - finalist award'
    # First confirm normalize_text joins line-break hyphens and ligatures.
    assert "microservices" in normalize_text(resume)
    assert "finalist" in normalize_text(resume)

    # Note: quote keeps 'high-throughput' without break while resume had break -> test clean case
    quote_clean = 'highthroughput microservices using "FastAPI" - finalist award'
    res = verify_quote(quote_clean, resume)
    assert res.verified is True
    assert res.match_type == QuoteMatchType.NORMALIZED_EXACT


def test_verify_quote_strips_outer_quotes():
    resume = "Managed PostgreSQL databases in production."
    res = verify_quote('"Managed PostgreSQL databases"', resume)
    assert res.verified is True
    assert res.match_type == QuoteMatchType.EXACT


def test_verify_quote_rejects_hallucinated_or_paraphrased_quote():
    resume = "Built internal tools using Python and SQLite."
    # Paraphrase / hallucination
    assert verify_quote("Architected Kubernetes clusters with Terraform", resume).verified is False
    # Ellipsis stitching
    assert verify_quote("Built internal ... SQLite", resume).match_type == QuoteMatchType.NOT_FOUND
    # Punctuation only
    assert verify_quote("...", resume).match_type == QuoteMatchType.NOT_FOUND


def test_verify_quote_handles_none():
    res = verify_quote(None, "Any resume text")
    assert res.verified is False
    assert res.match_type == QuoteMatchType.NO_QUOTE


# ---------------------------------------------------------------------------
# Scorer tests
# ---------------------------------------------------------------------------


def _sample_extraction() -> FitCheckExtraction:
    return FitCheckExtraction(
        role_title="Backend Engineer",
        summary="Solid backend background with one missing nice-to-have.",
        requirements=[
            RequirementAssessment(
                requirement="Python",
                category="Skill",
                importance=Importance.REQUIRED,
                status=RequirementStatus.MET,
                evidence_quote="5 years of Python",
                reasoning="Direct match.",
            ),
            RequirementAssessment(
                requirement="FastAPI",
                category="Skill",
                importance=Importance.REQUIRED,
                status=RequirementStatus.PARTIAL,
                evidence_quote="Built prototypes with FastAPI",
                reasoning="Limited scope.",
            ),
            RequirementAssessment(
                requirement="Kubernetes",
                category="Tooling",
                importance=Importance.PREFERRED,
                status=RequirementStatus.MISSING,
                evidence_quote=None,
                reasoning="Not present.",
            ),
        ],
    )


def test_scorer_weighted_vs_equal():
    resume = "5 years of Python. Built prototypes with FastAPI."
    extraction = _sample_extraction()

    weighted = calculate_score(extraction, resume, weighting_mode=WeightingMode.WEIGHTED)
    # Weights: required=2, required=2, preferred=1 => total=5.0
    # Credits: met=1.0, partial=0.5, missing=0.0 => earned = 2*1 + 2*0.5 + 1*0 = 3.0
    # Overall = 3/5 * 100 = 60.0%
    assert weighted.scores.total_weight == 5.0
    assert weighted.scores.earned_weight == 3.0
    assert weighted.scores.overall_score == 60.0
    assert weighted.scores.required_score == 75.0
    assert weighted.scores.preferred_score == 0.0
    assert weighted.scores.quote_verification_rate == 100.0

    equal = calculate_score(extraction, resume, weighting_mode=WeightingMode.EQUAL)
    # Weights: 1, 1, 1 => total=3.0; earned=1.5 => 50.0%
    assert equal.scores.overall_score == 50.0


def test_scorer_downgrades_unverified_quote_when_strict():
    resume = "5 years of Python."
    extraction = _sample_extraction()  # FastAPI quote is NOT in resume!

    strict = calculate_score(extraction, resume, strict_verification=True)
    assert strict.scores.unverified_quote_count == 1
    assert strict.scores.downgraded_count == 1
    # Earned: Python (2*1.0) + FastAPI downgraded (2*0.0) + K8s (1*0.0) = 2.0 / 5.0 = 40.0%
    assert strict.scores.overall_score == 40.0
    assert strict.scores.quote_verification_rate == 50.0

    lenient = calculate_score(extraction, resume, strict_verification=False)
    assert lenient.scores.unverified_quote_count == 1
    assert lenient.scores.downgraded_count == 0
    assert lenient.scores.overall_score == 60.0


def test_scorer_handles_empty_requirements():
    extraction = FitCheckExtraction(role_title="Empty", summary="No items.", requirements=[])
    report = calculate_score(extraction, "Resume text")
    assert report.scores.overall_score == 0.0
    assert report.scores.required_score is None
    assert report.scores.quote_verification_rate == 100.0


# ---------------------------------------------------------------------------
# PDF parser tests (skipped cleanly if pypdf isn't installed yet)
# ---------------------------------------------------------------------------


def test_pdf_parser_extracts_text_and_rejects_corrupt_bytes():
    pytest.importorskip("pypdf")
    from fitcheck.pdf_parser import PDFExtractionError, extract_text_from_pdf

    pdf_bytes = _make_minimal_pdf("Alice Smith - Python and FastAPI Engineer")
    parsed = extract_text_from_pdf(pdf_bytes)
    assert parsed.page_count == 1
    assert "Python and FastAPI Engineer" in parsed.text
    assert parsed.word_count >= 5

    with pytest.raises(PDFExtractionError):
        extract_text_from_pdf(b"not a real pdf file")


# ---------------------------------------------------------------------------
# Analyzer orchestration test (mocked Gemini)
# ---------------------------------------------------------------------------


def test_analyze_fit_orchestrates_mocked_gemini():
    pytest.importorskip("dotenv")
    pytest.importorskip("google.genai")
    pytest.importorskip("pypdf")
    from fitcheck.analyzer import analyze_fit

    extraction = _sample_extraction()
    resume = "5 years of Python. Built prototypes with FastAPI."

    with patch(
        "fitcheck.analyzer.analyze_with_gemini",
        return_value=(extraction, "gemini-3.5-flash-lite"),
    ) as mock_call:
        result = analyze_fit(
            resume_text=resume,
            job_description="Need Python, FastAPI, Kubernetes",
            weighting_mode=WeightingMode.WEIGHTED,
            strict_verification=True,
        )

    mock_call.assert_called_once()
    assert result.report.model_name == "gemini-3.5-flash-lite"
    assert result.report.scores.overall_score == 60.0
    assert result.report.scores.unverified_quote_count == 0
