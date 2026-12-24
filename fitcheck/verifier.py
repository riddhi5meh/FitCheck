"""Deterministic quote verification against extracted resume text.

PDF text extraction commonly introduces extra newlines, ligatures, non-breaking
spaces, curly quotes, or hyphenated line breaks. This module checks:
  1. Exact literal substring match against the raw resume text.
  2. Normalized exact substring match (Unicode NFKC, typography unification,
     hyphenated line-break joining, collapsed whitespace, case-insensitive).

Paraphrased, stitched ('...'), or hallucinated quotes are NOT accepted and are
reported as NOT_FOUND so the scorer and UI can flag or downgrade them.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from fitcheck.schemas import QuoteMatchType, QuoteVerificationResult

_TYPOGRAPHY_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",   # left single quotation mark
        "\u2019": "'",   # right single quotation mark
        "\u201c": '"',   # left double quotation mark
        "\u201d": '"',   # right double quotation mark
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2212": "-",   # minus sign
        "\u00a0": " ",   # non-breaking space
        "\u2022": " ",   # bullet
        "\u25e6": " ",   # white bullet
        "\u25aa": " ",   # small black square
        "\u25b8": " ",   # small right triangle
    }
)

_HYPHEN_BREAK_RE = re.compile(r"(?<=\w)-\s*\r?\n\s*(?=\w)")
_WHITESPACE_RE = re.compile(r"\s+")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def normalize_text(text: str) -> str:
    """Normalize text for strict whitespace- and typography-tolerant matching."""
    # Decompose ligatures (e.g. 'ﬁ' -> 'fi') and normalize compatibility chars.
    normalized = unicodedata.normalize("NFKC", text)
    # Rejoin words hyphenated across PDF line breaks.
    normalized = _HYPHEN_BREAK_RE.sub("", normalized)
    # Unify curly quotes, dashes, bullets, and non-breaking spaces.
    normalized = normalized.translate(_TYPOGRAPHY_TRANSLATION)
    # Collapse all whitespace sequences (spaces, tabs, newlines) into one space.
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip().lower()
    return normalized


def _strip_outer_quotes(text: str) -> str:
    """Strip matching outer quote characters if the model wrapped a snippet."""
    stripped = text.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {'"', "'"}:
        return stripped[1:-1].strip()
    return stripped


def _extract_raw_snippet(raw_text: str, quote: str) -> Optional[str]:
    """Best-effort recovery of the original raw resume slice for display."""
    tokens = [re.escape(tok) for tok in quote.split() if tok]
    if not tokens:
        return None
    pattern = r"\s+".join(tokens)
    match = re.search(pattern, raw_text, flags=re.IGNORECASE)
    if match:
        return match.group(0)
    return quote


def verify_quote(quote: Optional[str], resume_text: str) -> QuoteVerificationResult:
    """Verify whether `quote` appears verbatim inside `resume_text`.

    Args:
        quote: Evidence quote proposed by the LLM (may be None/empty).
        resume_text: Full extracted text of the candidate's resume PDF.

    Returns:
        A `QuoteVerificationResult` indicating match status and explanation.
    """
    if quote is None or not quote.strip():
        return QuoteVerificationResult(
            verified=False,
            match_type=QuoteMatchType.NO_QUOTE,
            matched_snippet=None,
            note="No evidence quote was provided.",
        )

    candidate = _strip_outer_quotes(quote)
    if not _HAS_ALNUM_RE.search(candidate):
        return QuoteVerificationResult(
            verified=False,
            match_type=QuoteMatchType.NOT_FOUND,
            matched_snippet=None,
            note="Quote contains no alphanumeric content to verify.",
        )

    # 1. Literal exact substring match.
    if candidate in resume_text:
        return QuoteVerificationResult(
            verified=True,
            match_type=QuoteMatchType.EXACT,
            matched_snippet=candidate,
            note="Exact character-for-character match found in resume.",
        )

    # 2. Normalized exact substring match (tolerates PDF line breaks & typography).
    norm_resume = normalize_text(resume_text)
    norm_quote = normalize_text(candidate)

    if norm_quote and norm_quote in norm_resume:
        snippet = _extract_raw_snippet(resume_text, candidate)
        return QuoteVerificationResult(
            verified=True,
            match_type=QuoteMatchType.NORMALIZED_EXACT,
            matched_snippet=snippet,
            note="Exact match found after normalizing whitespace, line breaks, case, and typography.",
        )

    return QuoteVerificationResult(
        verified=False,
        match_type=QuoteMatchType.NOT_FOUND,
        matched_snippet=None,
        note="Quote was NOT found in the resume text (possible paraphrase, ellipsis, or hallucination).",
    )
