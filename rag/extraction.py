"""
extraction.py
-------------
Pulls raw text out of uploaded documents.

Supported formats: .pdf, .txt, .md
Each function returns plain text (str). Extraction errors are raised as
ExtractionError so the UI layer can show a clean message instead of a
stack trace (see "Basic handling for invalid files" requirement).
"""

from __future__ import annotations
import io
from dataclasses import dataclass


class ExtractionError(Exception):
    """Raised when a file cannot be read or contains no usable text."""


@dataclass
class ExtractedDocument:
    filename: str
    text: str
    num_pages: int = 1


def extract_text(filename: str, file_bytes: bytes) -> ExtractedDocument:
    """
    Dispatch to the right extractor based on file extension.
    Raises ExtractionError on unsupported types, empty files, or corrupt PDFs.
    """
    if not file_bytes:
        raise ExtractionError(f"'{filename}' is empty.")

    lower = filename.lower()

    if lower.endswith(".pdf"):
        return _extract_pdf(filename, file_bytes)
    elif lower.endswith(".txt") or lower.endswith(".md"):
        return _extract_plain_text(filename, file_bytes)
    else:
        raise ExtractionError(
            f"'{filename}' is not a supported file type. "
            "Please upload a .pdf, .txt, or .md file."
        )


def _extract_plain_text(filename: str, file_bytes: bytes) -> ExtractedDocument:
    try:
        text = file_bytes.decode("utf-8", errors="ignore")
    except Exception as e:
        raise ExtractionError(f"Could not decode '{filename}' as text: {e}")

    text = text.strip()
    if not text:
        raise ExtractionError(f"'{filename}' contains no readable text.")

    return ExtractedDocument(filename=filename, text=text, num_pages=1)


def _extract_pdf(filename: str, file_bytes: bytes) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ExtractionError(
            "pypdf is not installed. Run: pip install pypdf"
        ) from e

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as e:
        raise ExtractionError(f"'{filename}' could not be opened as a PDF: {e}")

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ExtractionError(
                f"'{filename}' is password-protected and could not be read."
            )

    pages_text = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception:
            pages_text.append("")

    full_text = "\n\n".join(pages_text).strip()

    if not full_text:
        raise ExtractionError(
            f"'{filename}' has no extractable text. "
            "It may be a scanned/image-only PDF (would need OCR, which this "
            "prototype does not include)."
        )

    return ExtractedDocument(
        filename=filename, text=full_text, num_pages=len(reader.pages)
    )
