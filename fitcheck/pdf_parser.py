"""PDF text extraction utilities for resume uploads."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError

PDFSource = Union[str, Path, bytes, BinaryIO]


class PDFExtractionError(Exception):
    """Raised when a resume PDF cannot be read or contains no extractable text."""


class ParsedResume(BaseModel):
    """Structured result of extracting text from a resume PDF."""

    text: str = Field(description="Full extracted resume text with pages joined by blank lines.")
    page_count: int = Field(ge=0)
    pages: list[str] = Field(default_factory=list)
    word_count: int = Field(ge=0)


def extract_text_from_pdf(source: PDFSource) -> ParsedResume:
    """Extract selectable text from a PDF file path, bytes, or binary stream.

    Raises:
        PDFExtractionError: If the file is corrupt, encrypted, or appears to be
            image-only (no extractable text).
    """
    try:
        if isinstance(source, (str, Path)):
            reader = PdfReader(str(source))
        elif isinstance(source, bytes):
            reader = PdfReader(io.BytesIO(source))
        else:
            # Reset stream position in case Streamlit or caller read it earlier.
            if hasattr(source, "seek"):
                source.seek(0)
            reader = PdfReader(source)
    except (PdfReadError, OSError, ValueError) as exc:
        raise PDFExtractionError(f"Could not read PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise PDFExtractionError("PDF is password-protected and cannot be read.") from exc
        if not decrypted:
            raise PDFExtractionError("PDF is password-protected and cannot be read.")

    pages: list[str] = []
    for page in reader.pages:
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise PDFExtractionError(f"Failed while extracting text from PDF page: {exc}") from exc
        cleaned = raw_text.replace("\x00", "").strip()
        if cleaned:
            pages.append(cleaned)

    full_text = "\n\n".join(pages).strip()
    if not full_text:
        raise PDFExtractionError(
            "No extractable text was found in this PDF. "
            "It may be a scanned/image-only resume—please upload a text-based PDF."
        )

    return ParsedResume(
        text=full_text,
        page_count=len(reader.pages),
        pages=pages,
        word_count=len(full_text.split()),
    )
