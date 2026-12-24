"""Gemini API client using google-genai with Pydantic-validated structured outputs."""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from fitcheck.schemas import FitCheckExtraction

DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are FitCheck, a strict, evidence-based technical recruiter and resume evaluator.

Your job is to compare a candidate's RESUME against a JOB DESCRIPTION and return structured JSON matching the provided schema.

Rules:
1. Extract every concrete, distinct requirement from the JOB DESCRIPTION (skills, years of experience, tools, frameworks, education, certifications, domain knowledge, soft skills/leadership). Avoid vague filler like "fast-paced environment" unless clearly actionable.
2. Mark `importance` as:
   - "required" for must-have qualifications, core responsibilities, or explicitly required skills.
   - "preferred" for nice-to-have, bonus, "plus", or preferred qualifications.
3. For each requirement, assign `status`:
   - "met": the resume contains clear, direct evidence satisfying the requirement.
   - "partial": the resume shows related, transferable, or incomplete evidence (e.g., fewer years than asked, adjacent tool, limited scope).
   - "missing": the resume contains no evidence for the requirement.
4. Evidence quote rule (STRICT — verified in code!):
   - For "met" and "partial", `evidence_quote` MUST be copied VERBATIM character-for-character as a single contiguous substring from the RESUME text.
   - Do NOT paraphrase, summarize, fix typos, change words, or stitch separate sentences together with "...".
   - Keep the quote concise (one relevant bullet or phrase that actually appears verbatim in the resume).
   - For "missing", set `evidence_quote` to null.
5. Do NOT compute, estimate, or mention a numeric match score anywhere in `summary` or `reasoning`. Scoring is performed deterministically in Python.
6. Base every judgment strictly on what is written in the RESUME. Do not assume unstated skills.
"""


class GeminiConfigError(Exception):
    """Raised when the Gemini API key or configuration is missing/invalid."""


class GeminiAnalysisError(Exception):
    """Raised when the Gemini API call fails or returns invalid structured output."""


def load_env_config() -> tuple[Optional[str], str]:
    """Load `.env` and return `(api_key, model_name)` without exposing secrets."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        api_key = api_key.strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            api_key = None
    model_name = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return api_key, model_name


def _build_user_prompt(resume_text: str, job_description: str) -> str:
    return (
        "Analyze the candidate's resume against the job description.\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{job_description.strip()}\n\n"
        "=== RESUME TEXT (copy evidence_quote verbatim from here) ===\n"
        f"{resume_text.strip()}\n"
    )


def analyze_with_gemini(
    resume_text: str,
    job_description: str,
    *,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: float = 0.0,
) -> tuple[FitCheckExtraction, str]:
    """Call Gemini to extract requirements and assess them with Pydantic validation.

    Returns:
        A tuple of `(FitCheckExtraction, resolved_model_name)`.
    """
    if not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    env_key, env_model = load_env_config()
    resolved_key = api_key or env_key
    resolved_model = (model_name or env_model).strip()

    if not resolved_key:
        raise GeminiConfigError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Copy .env.example to .env and add your real Gemini API key."
        )

    client = genai.Client(api_key=resolved_key)
    prompt = _build_user_prompt(resume_text, job_description)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=FitCheckExtraction,
        temperature=temperature,
    )

    try:
        response = client.models.generate_content(
            model=resolved_model,
            contents=prompt,
            config=config,
        )
    except Exception as exc:
        raise GeminiAnalysisError(f"Gemini API request failed: {exc}") from exc

    raw_text = response.text
    if not raw_text:
        raise GeminiAnalysisError("Gemini returned an empty response.")

    try:
        extraction = FitCheckExtraction.model_validate_json(raw_text)
    except ValidationError as exc:
        raise GeminiAnalysisError(
            f"Gemini response failed Pydantic validation: {exc}"
        ) from exc

    return extraction, resolved_model
