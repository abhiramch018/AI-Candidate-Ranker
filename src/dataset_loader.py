"""Load and normalise candidate profiles from JSON / JSONL dataset files.

Schema source: candidate_schema.json
Each record has: candidate_id, profile, career_history, education,
                 skills, certifications, languages, redrob_signals
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.parser import SKILLS_LEXICON, _max_degree_level
from src.utils import normalize_skills



# Proficiency weight used to build a ranked skill text blob
_PROFICIENCY_WEIGHT = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "expert": 4,
}

_DEGREE_LEVEL = {
    "phd": 4, "ph.d": 4, "doctorate": 4, "doctoral": 4,
    "m.e": 3, "m.e.": 3, "master": 3, "masters": 3, "mba": 3,
    "m.s": 3, "m.sc": 3, "m.tech": 3, "mtech": 3,
    "b.e": 2, "b.e.": 2, "bachelor": 2, "bachelors": 2,
    "b.s": 2, "b.sc": 2, "b.tech": 2, "btech": 2, "undergraduate": 2,
    "associate": 1, "diploma": 1,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _expand_skills_to_lexicon(raw_skill_names: list[str]) -> list[str]:
    """Expand compound JSON skill names into SKILLS_LEXICON tokens.

    e.g. "Fine-tuning LLMs" → adds "llm", "fine-tuning"
         "Speech Recognition" → adds "nlp" (via text scan)
         "Image Classification" → adds "computer vision"

    Returns the original names PLUS any lexicon matches found within them.
    """
    combined_text = " ".join(raw_skill_names).lower()
    extra: list[str] = []
    for lexicon_skill in SKILLS_LEXICON:
        pattern = re.escape(lexicon_skill)
        if re.search(rf"\b{pattern}\b", combined_text):
            extra.append(lexicon_skill)
    return raw_skill_names + extra

def load_candidates(content: bytes, filename: str) -> list[dict[str, Any]]:
    """Parse a .json or .jsonl byte blob into a validated list of internal candidate dicts.

    Raises:
        ValueError: For empty files, invalid JSON, or zero valid candidates.

    Returns:
        List of internal candidate dicts, deduplicated by candidate_id.
    """
    # ── File-level validation ─────────────────────────────────────────────────
    if not content:
        raise ValueError("The uploaded dataset file is empty. Please upload a valid JSON or JSONL file.")
    if len(content) < 10:
        raise ValueError("The uploaded dataset file is too small to contain valid candidate data.")

    fname = filename.lower()
    try:
        if fname.endswith(".jsonl"):
            records = _parse_jsonl(content)
        else:
            records = _parse_json(content)
    except ValueError:
        raise   # re-raise with the original user-friendly message
    except Exception as exc:
        raise ValueError(f"Failed to read the dataset file '{filename}': {exc}") from exc

    if not records:
        raise ValueError(
            f"No records found in '{filename}'. "
            "Ensure the file is a JSON array or JSONL with one record per line."
        )

    # ── Record-level conversion with deduplication ────────────────────────────
    seen_ids:   set[str]          = set()
    duplicates: list[str]         = []
    valid:      list[dict[str, Any]] = []
    errors:     list[str]         = []

    for idx, raw in enumerate(records):
        if not isinstance(raw, dict):
            errors.append(f"Record #{idx + 1}: not a JSON object — skipped.")
            continue

        try:
            candidate = _to_internal(raw)
        except Exception as exc:
            errors.append(f"Record #{idx + 1}: conversion error — {exc} — skipped.")
            continue

        cid = candidate.get("candidate_id", "")
        if cid in seen_ids:
            duplicates.append(cid)
            # Keep the last occurrence (overwrite)
            valid = [c for c in valid if c.get("candidate_id") != cid]
        seen_ids.add(cid)
        valid.append(candidate)

    # ── Summary warnings ──────────────────────────────────────────────────────
    # Attach as metadata so the UI can surface them if needed (non-fatal)
    if errors or duplicates:
        import warnings
        if errors:
            warnings.warn(
                f"{len(errors)} records skipped during loading: " + "; ".join(errors[:5]),
                stacklevel=2,
            )
        if duplicates:
            warnings.warn(
                f"{len(duplicates)} duplicate candidate IDs found (kept last): "
                + ", ".join(duplicates[:5]),
                stacklevel=2,
            )

    if not valid:
        raise ValueError(
            f"No valid candidates could be loaded from '{filename}'. "
            f"Processed {len(records)} records, all failed validation. "
            f"First error: {errors[0] if errors else 'unknown'}"
        )

    return valid


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def _parse_jsonl(content: bytes) -> list[dict]:
    """Parse a JSONL byte blob — one JSON object per line.

    Skips blank lines and malformed lines silently.
    Raises ValueError if the file decodes to nothing or has zero parseable lines.
    """
    try:
        text = content.decode("utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"JSONL file could not be decoded as UTF-8: {exc}") from exc

    records = []
    bad_lines = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            records.append(obj)
        except json.JSONDecodeError as exc:
            bad_lines += 1
            if bad_lines <= 3:
                import warnings
                warnings.warn(f"JSONL line {line_no} is not valid JSON ({exc}) — skipped.", stacklevel=4)

    if not records:
        raise ValueError(
            "The JSONL file contains no parseable records. "
            "Ensure each line is a valid JSON object like {\"candidate_id\": \"...\", ...}."
        )
    return records


def _parse_json(content: bytes) -> list[dict]:
    """Parse a JSON byte blob containing either a list of candidates or a single object.

    Raises ValueError with a user-friendly message on parse failure.
    """
    try:
        text = content.decode("utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"JSON file could not be decoded as UTF-8: {exc}") from exc

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # Give the user the exact location so they can fix it
        raise ValueError(
            f"Invalid JSON in the dataset file: {exc}. "
            "Check that the file is a valid JSON array ([...]) or JSON object ({...})."
        ) from exc

    if isinstance(data, list):
        if not data:
            raise ValueError("The JSON file contains an empty array — no candidates found.")
        return data
    if isinstance(data, dict):
        # Single candidate wrapped in an object
        return [data]
    raise ValueError(
        f"Unexpected JSON structure: got {type(data).__name__}. "
        "Expected a JSON array of candidates or a single candidate object."
    )


# ---------------------------------------------------------------------------
# Schema → internal dict mapping
# ---------------------------------------------------------------------------

def _to_internal(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one schema record to the internal format expected by ranking.py."""

    # ── Field extraction with type-safe defaults ──────────────────────────────
    # Every field is validated and coerced to the expected type.
    # None values and wrong types are replaced with safe defaults.
    candidate_id: str = str(record.get("candidate_id") or f"CAND_{id(record):08x}").strip() or f"CAND_{id(record):08x}"
    profile: dict = record.get("profile") if isinstance(record.get("profile"), dict) else {}
    career_history: list[dict] = [
        c for c in (record.get("career_history") or []) if isinstance(c, dict)
    ]
    education_list: list[dict] = [
        e for e in (record.get("education") or []) if isinstance(e, dict)
    ]
    skills_list: list[dict] = [
        s for s in (record.get("skills") or []) if isinstance(s, dict)
    ]
    certifications_list: list[dict] = [
        c for c in (record.get("certifications") or []) if isinstance(c, dict)
    ]
    redrob: dict = record.get("redrob_signals") if isinstance(record.get("redrob_signals"), dict) else {}

    # ── Skills ──────────────────────────────────────────────────────────────
    # Keep original JSON skill names AND extract matching SKILLS_LEXICON tokens
    # from them so that compound phrases like "Fine-tuning LLMs" match the
    # JD lexicon's "llm", "Speech Recognition" matches "nlp", etc.
    raw_skill_names: list[str] = [s["name"] for s in skills_list if "name" in s]
    expanded = _expand_skills_to_lexicon(raw_skill_names)
    skill_names: list[str] = normalize_skills(expanded)

    # Assessment scores from redrob signals (dict of skill_name -> 0-100)
    assessment_scores: dict[str, float] = redrob.get("skill_assessment_scores", {}) or {}

    # ── Experience ──────────────────────────────────────────────────────────
    # Coerce years_of_experience to a non-negative float safely
    _raw_years = profile.get("years_of_experience")
    try:
        experience_years: float = max(0.0, float(_raw_years)) if _raw_years is not None else 0.0
    except (TypeError, ValueError):
        experience_years = 0.0

    # Build career history text list
    career_text_list: list[str] = []
    for job in career_history:
        title = job.get("title", "")
        company = job.get("company", "")
        desc = job.get("description", "")
        duration = job.get("duration_months", 0)
        line = f"{title} at {company} ({duration} months)"
        if desc:
            line += f" — {desc[:200]}"
        career_text_list.append(line)

    # ── Education ───────────────────────────────────────────────────────────
    education_strings: list[str] = []
    for edu in education_list:
        deg = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        inst = edu.get("institution", "")
        education_strings.append(f"{deg} in {field} from {inst}")

    education_level = _infer_education_level(education_list)

    # ── Certifications ──────────────────────────────────────────────────────
    cert_strings: list[str] = [
        f"{c.get('name', '')} ({c.get('issuer', '')}, {c.get('year', '')})"
        for c in certifications_list
    ]

    # ── Projects (derive from career descriptions + github signal) ──────────
    # No explicit projects field in schema; pull notable sentences from career
    projects: list[str] = _extract_project_snippets(career_history)

    # ── Raw text blob (used for semantic embedding) ──────────────────────────
    raw_text = _build_raw_text(profile, career_history, education_list, skills_list,
                               certifications_list, redrob)

    # ── Redrob signals (kept for potential future scoring) ──────────────────
    github_score = redrob.get("github_activity_score", -1)
    profile_completeness = redrob.get("profile_completeness_score", 0)
    open_to_work = redrob.get("open_to_work_flag", False)

    return {
        # Identity
        "candidate_id": candidate_id,
        "filename": candidate_id,            # ranking.py uses this as key
        "candidate_name": profile.get("anonymized_name", candidate_id),

        # Core fields expected by ranking.py
        "raw_text": raw_text,
        "skills": skill_names,
        "experience_years": experience_years,
        "experience_text": "\n".join(career_text_list),
        "education": education_strings,
        "education_level": education_level,
        "projects": projects,
        "certifications": cert_strings,
        "career_history": career_text_list,

        # Extra profile fields for UI display
        "headline": profile.get("headline", ""),
        "current_title": profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "location": profile.get("location", ""),
        "country": profile.get("country", ""),
        "current_industry": profile.get("current_industry", ""),
        "summary": profile.get("summary", ""),
        "open_to_work": open_to_work,
        "github_score": github_score,
        "profile_completeness": profile_completeness,
        "notice_period_days": redrob.get("notice_period_days"),
        "preferred_work_mode": redrob.get("preferred_work_mode", ""),
        "willing_to_relocate": redrob.get("willing_to_relocate", False),
        "assessment_scores": assessment_scores,
        "skill_proficiency": {
            s["name"]: s.get("proficiency", "beginner")
            for s in skills_list if "name" in s
        },
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _infer_education_level(education_list: list[dict]) -> int:
    """Return highest degree level (0–4) using schema degree field."""
    max_level = 0
    for edu in education_list:
        deg = edu.get("degree", "").lower()
        for keyword, level in _DEGREE_LEVEL.items():
            if keyword in deg:
                max_level = max(max_level, level)
    return max_level


def _extract_project_snippets(career_history: list[dict]) -> list[str]:
    """Pull achievement-style sentences from career descriptions as proxy for projects."""
    snippets: list[str] = []
    achievement_keywords = (
        "built", "designed", "developed", "created", "implemented",
        "launched", "led", "architected", "shipped", "deployed", "automated",
    )
    for job in career_history:
        desc = job.get("description", "")
        for sentence in desc.replace(". ", ".\n").splitlines():
            s = sentence.strip()
            if s and any(kw in s.lower() for kw in achievement_keywords):
                snippets.append(s[:160])
                if len(snippets) >= 6:
                    return snippets
    return snippets


def _build_raw_text(
    profile: dict,
    career_history: list[dict],
    education_list: list[dict],
    skills_list: list[dict],
    certifications_list: list[dict],
    redrob: dict,
) -> str:
    """Concatenate all text fields into one blob for semantic embedding."""
    parts: list[str] = []

    # Profile headline + summary
    if profile.get("headline"):
        parts.append(profile["headline"])
    if profile.get("summary"):
        parts.append(profile["summary"])

    # Skills with proficiency context
    skill_tokens = []
    for s in skills_list:
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        dur = s.get("duration_months", 0)
        endorsements = s.get("endorsements", 0)
        skill_tokens.append(f"{name} ({prof}, {dur}mo, {endorsements} endorsements)")
    if skill_tokens:
        parts.append("Skills: " + ", ".join(skill_tokens))

    # Assessment scores
    scores = redrob.get("skill_assessment_scores") or {}
    if scores:
        parts.append("Assessment scores: " + ", ".join(
            f"{k} {v:.0f}/100" for k, v in scores.items()
        ))

    # Career history
    for job in career_history:
        title = job.get("title", "")
        company = job.get("company", "")
        desc = job.get("description", "")
        duration = job.get("duration_months", 0)
        parts.append(f"{title} at {company} ({duration} months). {desc}")

    # Education
    for edu in education_list:
        deg = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        inst = edu.get("institution", "")
        tier = edu.get("tier", "")
        parts.append(f"{deg} in {field} from {inst} ({tier})")

    # Certifications
    for cert in certifications_list:
        parts.append(f"Certification: {cert.get('name', '')} by {cert.get('issuer', '')}")

    # Redrob signals (as text hints for embedding)
    github = redrob.get("github_activity_score", -1)
    if github >= 0:
        parts.append(f"GitHub activity score: {github}/100")
    if redrob.get("open_to_work_flag"):
        parts.append("Open to work.")

    return "\n".join(parts)
