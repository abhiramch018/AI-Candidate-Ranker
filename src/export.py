"""Export ranking results to CSV, Excel, JSON, and PDF."""

from __future__ import annotations

import io
import json
import re

import pandas as pd

# Challenge submission schema (column order is fixed)
# | Column       | Type    | Required | Description                              |
# |--------------|---------|----------|------------------------------------------|
# | candidate_id | string  | Yes      | CAND_XXXXXXX (7-digit ID from dataset)   |
# | rank         | integer | Yes      | 1–100, unique, non-increasing by score  |
# | score        | float   | Yes      | Match score in [0.0, 1.0], 6 decimals    |
# | reasoning    | string  | Yes      | Factual one-line explanation (≤300 chars)|
SUBMISSION_COLUMNS: list[str] = ["candidate_id", "rank", "score", "reasoning"]


def _submission_reasoning(result: dict) -> str:
    """Build a single-line factual reasoning string for submission.csv."""
    parts: list[str] = []

    years = result.get("experience_years")
    role = result.get("role", "")
    company = result.get("current_company", "")
    if years is not None and role:
        title = role.split(" at ")[0].strip() if " at " in role else role.strip()
        line = f"{float(years):.1f}yr {title}"
        if company:
            line += f" at {company}"
        parts.append(line)

    matched = result.get("matched_skills", [])
    if matched:
        skills_text = ", ".join(s.title() for s in matched[:6])
        parts.append(f"strong match on {skills_text}")

    recommendation = result.get("recommendation", "")
    if recommendation:
        parts.append(recommendation)

    if not parts:
        explanation = result.get("explanation", "")
        parts.append(explanation.split("\n")[0] if explanation else "Ranked by composite AI match score.")

    text = "; ".join(parts)
    text = re.sub(r"\s+", " ", text.replace("\n", " ").replace("\r", " ")).strip()
    return text[:300]


def _prepare_submission_rows(results: list[dict], top_n: int = 100) -> list[dict]:
    """Sort, tie-break, and format rows for challenge submission.csv."""
    top = results[:top_n]

    # Tie-break: higher score first; equal scores → candidate_id ascending
    ordered = sorted(
        top,
        key=lambda r: (
            -round(float(r["final_score"]) / 100.0, 6),
            str(r.get("candidate_id", r.get("filename", ""))),
        ),
    )

    rows: list[dict] = []
    for rank, result in enumerate(ordered, start=1):
        candidate_id = str(result.get("candidate_id", result.get("filename", ""))).strip()
        score = round(float(result["final_score"]) / 100.0, 6)
        rows.append(
            {
                "candidate_id": candidate_id,
                "rank": rank,
                "score": f"{score:.6f}",
                "reasoning": _submission_reasoning(result),
            }
        )
    return rows


def results_to_submission_csv_bytes(results: list[dict], top_n: int = 100) -> bytes:
    """Export top-N ranked candidates as submission.csv.

    Header (row 1): candidate_id,rank,score,reasoning
    Data rows: up to top_n candidates, ranks 1..N, scores in [0.0, 1.0].
    """
    rows = _prepare_submission_rows(results, top_n=top_n)
    df = pd.DataFrame(rows, columns=SUBMISSION_COLUMNS)
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "Rank": r["rank"],
            "Candidate Name": r["candidate_name"],
            "Candidate ID": r.get("candidate_id", r.get("filename", "")),
            "Final Score": r["final_score"],
            "Recommendation": r.get("recommendation", ""),
            "Explanation": r["explanation"],
        }
        for r in results
    ]
    return pd.DataFrame(rows)


def results_to_csv_bytes(results: list[dict]) -> bytes:
    df = _results_to_dataframe(results)
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def results_to_excel_bytes(results: list[dict]) -> bytes:
    df = _results_to_dataframe(results)
    buffer = io.BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    return buffer.getvalue()


def results_to_json_bytes(results: list[dict]) -> bytes:
    export = [
        {
            "rank": r["rank"],
            "candidate_id": r.get("candidate_id", r.get("filename", "")),
            "candidate_name": r["candidate_name"],
            "role": r.get("role", ""),
            "final_score": r["final_score"],
            "confidence_score": r.get("confidence_score", 0),
            "semantic_similarity": r["semantic_similarity"],
            "skill_match": r["skill_match"],
            "experience_match": r["experience_match"],
            "education_match": r.get("education_match", 0),
            "project_match": r.get("project_match", 0),
            "certification_match": r.get("certification_match", 0),
            "career_relevance": r.get("career_relevance", 0),
            "production_experience": r.get("production_experience", 0),
            "recommendation": r.get("recommendation", ""),
            "matched_skills": r.get("matched_skills", []),
            "missing_skills": r.get("missing_skills", []),
            "explanation": r["explanation"],
        }
        for r in results
    ]
    return json.dumps(export, indent=2).encode("utf-8")


def results_to_pdf_bytes(results: list[dict]) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AI Candidate Ranking Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.ln(4)

    for r in results:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            0, 8,
            f"#{r['rank']} {r['candidate_name']} - Score: {r['final_score']}/100",
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            0, 6,
            f"Recommendation: {r.get('recommendation', 'N/A')}",
            new_x="LMARGIN", new_y="NEXT",
        )
        pdf.multi_cell(0, 5, f"Summary: {r['explanation']}")
        pdf.ln(3)

    return bytes(pdf.output())
