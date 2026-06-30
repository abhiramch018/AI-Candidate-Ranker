"""Export ranking results to CSV, Excel, JSON, and PDF."""

from __future__ import annotations

import io
import json

import pandas as pd


def results_to_submission_csv_bytes(results: list[dict], top_n: int = 100) -> bytes:
    """Export top-N ranked candidates as submission.csv.

    Ranks ALL candidates (already sorted by caller), then slices top_n.
    Columns: candidate_id, rank, score
    """
    top = results[:top_n]
    rows = [
        {
            "candidate_id": r.get("candidate_id", r.get("filename", "")),
            "rank": r["rank"],
            "score": r["final_score"],
        }
        for r in top
    ]
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _results_to_dataframe(results: list[dict]) -> pd.DataFrame:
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
