"""Document text extraction from PDF, DOCX, and TXT files."""

from __future__ import annotations

import io
from typing import Any

import pdfplumber
from docx import Document

from src.utils import (
    CorruptedPDFError,
    EmptyDocumentError,
    get_extension,
    validate_file,
    JD_EXTENSIONS,
    RESUME_EXTENSIONS,
)


def extract_text_from_bytes(
    filename: str,
    content: bytes,
    *,
    is_job_description: bool = False,
) -> dict[str, Any]:
    """
    Extract text from an uploaded file.

    Returns dict with keys: filename, text, format.
    """
    allowed = JD_EXTENSIONS if is_job_description else RESUME_EXTENSIONS
    validate_file(filename, content, allowed)

    ext = get_extension(filename)
    if ext == ".pdf":
        text = _extract_pdf(content, filename)
    elif ext == ".docx":
        text = _extract_docx(content, filename)
    elif ext == ".txt":
        text = _extract_txt(content, filename)
    else:
        text = ""

    cleaned = text.strip()
    if not cleaned:
        raise EmptyDocumentError(
            f"No readable text found in '{filename}'. The file may be empty or invalid."
        )

    return {"filename": filename, "text": cleaned, "format": ext.lstrip(".")}


def _extract_pdf(content: bytes, filename: str) -> str:
    """Extract text from a PDF using pdfplumber."""
    try:
        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
        return "\n".join(pages)
    except Exception as exc:
        raise CorruptedPDFError(
            f"Could not read PDF '{filename}'. The file may be corrupted or password-protected."
        ) from exc


def _extract_docx(content: bytes, filename: str) -> str:
    """Extract text from a DOCX file including tables."""
    try:
        doc = Document(io.BytesIO(content))
        parts: list[str] = []

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text)

        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        return "\n".join(parts)
    except Exception as exc:
        raise EmptyDocumentError(
            f"Could not read DOCX '{filename}'. The file may be corrupted."
        ) from exc


def _extract_txt(content: bytes, filename: str) -> str:
    """Extract text from a plain-text file."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")
