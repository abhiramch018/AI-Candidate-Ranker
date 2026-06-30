"""Shared utilities for validation, normalization, and export."""

from __future__ import annotations

import io
import re
from typing import Iterable

import numpy as np
import pandas as pd

# File type whitelists
JD_EXTENSIONS = {".pdf", ".docx", ".txt"}
RESUME_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


class UnsupportedFileTypeError(Exception):
    """Raised when an uploaded file has a disallowed extension."""


class EmptyDocumentError(Exception):
    """Raised when a document contains no extractable text."""


class CorruptedPDFError(Exception):
    """Raised when a PDF cannot be parsed."""


class InvalidDocumentError(Exception):
    """Raised for general document processing failures."""


def get_extension(filename: str) -> str:
    """Return lowercase file extension including the dot."""
    if "." not in filename:
        return ""
    return "." + filename.rsplit(".", 1)[-1].lower()


def validate_file(
    filename: str,
    content: bytes,
    allowed_extensions: set[str],
) -> None:
    """Validate file extension, size, and non-empty content."""
    ext = get_extension(filename)
    if ext not in allowed_extensions:
        allowed = ", ".join(sorted(allowed_extensions))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or 'unknown'}' for '{filename}'. Allowed: {allowed}"
        )

    if not content:
        raise EmptyDocumentError(f"File '{filename}' is empty.")

    if len(content) > MAX_FILE_SIZE_BYTES:
        raise InvalidDocumentError(
            f"File '{filename}' exceeds the maximum size of 10 MB."
        )


def normalize_skills(skills: Iterable[str]) -> list[str]:
    """Lowercase, strip, and deduplicate skills while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for skill in skills:
        cleaned = skill.strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def jaccard_similarity(list_a: list[str], list_b: list[str]) -> float:
    """Compute Jaccard similarity between two lists of strings."""
    set_a = set(normalize_skills(list_a))
    set_b = set(normalize_skills(list_b))
    if not set_a and not set_b:
        return 0.0
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


def overlap_ratio(candidate_items: list[str], reference_items: list[str]) -> float:
    """Fraction of reference items found in candidate items."""
    ref = set(normalize_skills(reference_items))
    cand = set(normalize_skills(candidate_items))
    if not ref:
        return 0.5  # neutral when JD has no explicit items
    return len(ref & cand) / len(ref)


def min_max_normalize(scores: list[float]) -> list[float]:
    """Normalize scores to 0–1 range; identical scores map to 1.0."""
    if not scores:
        return []
    arr = np.array(scores, dtype=float)
    min_val, max_val = arr.min(), arr.max()
    if max_val == min_val:
        return [1.0] * len(scores)
    return ((arr - min_val) / (max_val - min_val)).tolist()


def clamp_score(score: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a score within the given bounds."""
    return max(low, min(high, score))


def parse_years_of_experience(text: str) -> float | None:
    """Extract years of experience from free text."""
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)",
        r"(?:minimum|min\.?|at\s+least)\s+(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
    ]
    text_lower = text.lower()
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            return float(match.group(1))
    return None


def parse_career_years_from_history(text: str) -> float | None:
    """Estimate total years from date ranges like 2018–2023 or 2018 - Present."""
    ranges = re.findall(
        r"(?:19|20)\d{2}\s*[-–—to]+\s*(?:(?:19|20)\d{2}|present|current)",
        text,
        flags=re.IGNORECASE,
    )
    if not ranges:
        return parse_years_of_experience(text)

    total = 0.0
    from datetime import datetime

    current_year = datetime.now().year
    for span in ranges:
        years = re.findall(r"(?:19|20)\d{2}", span)
        if len(years) >= 2:
            total += int(years[1]) - int(years[0])
        elif len(years) == 1:
            total += current_year - int(years[0])
    return total if total > 0 else parse_years_of_experience(text)


def keyword_overlap_score(text_a: str, text_b: str, keywords: list[str]) -> float:
    """Score overlap of keywords between two text blocks."""
    if not keywords:
        return 0.0
    text_a_lower = text_a.lower()
    text_b_lower = text_b.lower()
    hits = sum(
        1 for kw in keywords if kw.lower() in text_a_lower and kw.lower() in text_b_lower
    )
    return hits / len(keywords)


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert ranking results to a display-ready DataFrame."""
    rows = [
        {
            "Rank": r["rank"],
            "Candidate Name": r["candidate_name"],
            "Final Score": r["final_score"],
            "Explanation": r["explanation"],
        }
        for r in results
    ]
    return pd.DataFrame(rows)


def friendly_error_message(exc: Exception) -> str:
    """Map internal exceptions to user-friendly messages."""
    if isinstance(exc, UnsupportedFileTypeError):
        return str(exc)
    if isinstance(exc, EmptyDocumentError):
        return str(exc)
    if isinstance(exc, CorruptedPDFError):
        return str(exc)
    if isinstance(exc, InvalidDocumentError):
        return str(exc)
    return f"An unexpected error occurred: {exc}"
