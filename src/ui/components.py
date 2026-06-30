"""HTML rendering helpers for the enterprise dashboard UI."""

from __future__ import annotations

import html
from typing import Any


def _esc(text: str) -> str:
    return html.escape(str(text))


def initials(name: str) -> str:
  parts = name.split()
  if len(parts) >= 2:
      return (parts[0][0] + parts[-1][0]).upper()
  return name[:2].upper() if name else "?"


def score_ring_svg(score: float, size: int = 80) -> str:
    """Render an SVG circular progress ring."""
    pct = min(100, max(0, score))
    r = (size - 8) / 2
    circ = 2 * 3.14159 * r
    offset = circ - (pct / 100) * circ
    return f"""
    <div class="score-ring" style="width:{size}px;height:{size}px">
        <svg width="{size}" height="{size}">
            <circle cx="{size/2}" cy="{size/2}" r="{r}"
                fill="none" stroke="rgba(255,255,255,0.06)" stroke-width="6"/>
            <circle cx="{size/2}" cy="{size/2}" r="{r}"
                fill="none" stroke="url(#grad)" stroke-width="6"
                stroke-dasharray="{circ}" stroke-dashoffset="{offset}"
                stroke-linecap="round"/>
            <defs>
                <linearGradient id="grad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" style="stop-color:#3B82F6"/>
                    <stop offset="100%" style="stop-color:#8B5CF6"/>
                </linearGradient>
            </defs>
        </svg>
        <span class="score-num">{pct:.0f}</span>
    </div>
    """


def badge_class(recommendation: str) -> str:
    mapping = {
        "Highly Recommended": "badge-success",
        "Recommended": "badge-primary",
        "Consider": "badge-warning",
        "Not Recommended": "badge-danger",
    }
    return mapping.get(recommendation, "badge-primary")


def render_navbar() -> str:
    return """
    <div class="nav-bar fade-in">
        <div class="nav-brand">
            <p class="nav-title">🤖 AI Candidate Ranking System</p>
            <p class="nav-sub">Semantic Resume Intelligence Platform</p>
        </div>
        <div class="nav-actions">
            <span class="nav-link">Settings</span>
            <span class="nav-link">🌙 Dark</span>
            <span class="nav-link">Help</span>
            <div class="nav-avatar">HR</div>
        </div>
    </div>
    """


def render_hero() -> str:
    return """
    <div class="hero slide-up">
        <div>
            <span class="hero-badge">Powered by Sentence Transformers + FAISS</span>
            <h1><span class="gradient-text">Find the Best Candidate in Seconds</span></h1>
            <p>Upload one Job Description and multiple Candidate Resumes.
            Our AI understands semantic similarity, skills, experience, education and projects
            to intelligently rank candidates.</p>
        </div>
        <div class="hero-visual">
            <div class="hero-orb"></div>
            <div class="hero-icon-wrap">🧠</div>
        </div>
    </div>
    """


def render_upload_card_header(icon: str, title: str, subtitle: str, formats: str) -> str:
    return f"""
    <div class="upload-card hover-lift">
        <h3>{icon} {_esc(title)}</h3>
        <p class="formats">{_esc(subtitle)}<br>Supported: {_esc(formats)}</p>
    """


def render_file_chips(filenames: list[str]) -> str:
    if not filenames:
        return "</div>"
    chips = "".join(f'<span class="file-chip">📎 {_esc(f)}</span>' for f in filenames)
    return f'<div style="margin-top:0.5rem">{chips}</div></div>'


def render_kpi_cards(
    candidates: int,
    best_name: str,
    highest: float,
    average: float,
) -> str:
    return f"""
    <div class="kpi-grid fade-in">
        <div class="kpi-card hover-lift">
            <div class="kpi-label">Candidates Uploaded</div>
            <div class="kpi-value">{candidates}</div>
            <div class="kpi-trend">↑ Ready for analysis</div>
        </div>
        <div class="kpi-card hover-lift">
            <div class="kpi-label">🏆 Best Match</div>
            <div class="kpi-value" style="font-size:1.1rem">{_esc(best_name)}</div>
            <div class="kpi-trend">Top ranked candidate</div>
        </div>
        <div class="kpi-card hover-lift">
            <div class="kpi-label">Highest Score</div>
            <div class="kpi-value">{highest:.1f}</div>
            <div class="kpi-trend">↑ Out of 100</div>
        </div>
        <div class="kpi-card hover-lift">
            <div class="kpi-label">Average Match Score</div>
            <div class="kpi-value">{average:.1f}</div>
            <div class="kpi-trend">Pool average</div>
        </div>
    </div>
    """


def _missing_skills_block(candidate: dict[str, Any]) -> str:
    """Render the Missing Skills section — never show a bare 'None'."""
    has_explicit = candidate.get("has_explicit_required", False)
    missing = candidate.get("missing_skills", [])

    if not has_explicit:
        return (
            '<div style="margin-top:0.65rem;font-size:0.82rem;color:var(--muted)">'
            "No explicit required skills were defined in the Job Description."
            "</div>"
        )

    if missing:
        tags = "".join(
            f'<span class="skill-tag skill-tag-missing">{_esc(s.title())}</span>'
            for s in missing[:6]
        )
        return f"""
                <div style="margin-top:0.65rem">
                    <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.3rem">Missing Required Skills</div>
                    {tags}
                </div>"""

    return (
        '<div style="margin-top:0.65rem">'
        '<div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.3rem">Missing Required Skills</div>'
        '<span class="muted" style="color:#4ade80">All required skills satisfied</span>'
        "</div>"
    )


def render_best_match(candidate: dict[str, Any]) -> str:
    matched = candidate.get("matched_skills", [])
    missing_block = _missing_skills_block(candidate)
    matched_label = (
        "Matched Required Skills"
        if candidate.get("has_explicit_required")
        else "Matched Skills"
    )
    matched_html = "".join(f'<span class="skill-tag">{_esc(s.title())}</span>' for s in matched[:8])
    badge = badge_class(candidate.get("recommendation", ""))
    exp = candidate.get("experience_years", "")
    edu = ", ".join(candidate.get("education", [])[:2]) if candidate.get("education") else "N/A"
    certs = ", ".join(candidate.get("certifications", [])[:2]) if candidate.get("certifications") else "None listed"

    return f"""
    <div class="best-match fade-in">
        <div class="best-match-header">🏆 Best Match</div>
        <div class="best-match-body">
            <div class="avatar">{initials(candidate.get("candidate_name", ""))}</div>
            <div>
                <div style="font-size:1.2rem;font-weight:700">{_esc(candidate.get("candidate_name",""))}</div>
                <div class="muted" style="font-size:0.85rem;margin-bottom:0.5rem">{_esc(candidate.get("role",""))}</div>
                <span class="badge {badge}">{_esc(candidate.get("recommendation",""))}</span>
                <div style="margin-top:0.85rem">
                    <div style="font-size:0.78rem;color:var(--muted);margin-bottom:0.3rem">{matched_label}</div>
                    {matched_html or '<span class="muted">No skill overlap detected</span>'}
                </div>
                {missing_block}
                <div style="margin-top:0.65rem;font-size:0.82rem;color:var(--muted)">
                    Experience: {exp or "N/A"} yrs &nbsp;|&nbsp; Education: {_esc(str(edu)[:80])} &nbsp;|&nbsp; Certifications: {_esc(str(certs)[:80])}
                </div>
                <div style="margin-top:0.75rem;font-size:0.88rem;line-height:1.5">
                    <strong>AI Summary:</strong> {_esc(candidate.get("explanation",""))}
                </div>
            </div>
            {score_ring_svg(candidate.get("final_score", 0))}
        </div>
    </div>
    """


def render_ranking_table(rows: list[dict[str, Any]]) -> str:
    body = ""
    for r in rows:
        rank_cls = "rank-gold" if r.get("rank") == 1 else ""
        badge = badge_class(r.get("recommendation", ""))
        body += f"""
        <tr class="{rank_cls}">
            <td>
                {'<span class="badge badge-gold">🥇 #1</span>' if r.get('rank')==1 else f"#{r.get('rank', '')}"}
            </td>
            <td>
                <div style="display:flex;align-items:center;gap:0.6rem">
                    <div class="avatar" style="width:36px;height:36px;font-size:0.75rem">{initials(r.get("candidate_name",""))}</div>
                    <div>
                        <div style="font-weight:600">{_esc(r.get("candidate_name",""))}</div>
                        <div class="muted" style="font-size:0.75rem">{_esc(r.get("role",""))}</div>
                    </div>
                </div>
            </td>
            <td>
                <strong>{r.get("final_score", 0):.1f}%</strong>
                <div class="progress-bar"><div class="progress-fill" style="width:{r.get('final_score',0)}%"></div></div>
            </td>
            <td>{r.get("semantic_similarity", 0):.1f}%</td>
            <td>{r.get("skill_match", 0):.1f}%</td>
            <td>{r.get("experience_match", 0):.1f}%</td>
            <td><span class="badge {badge}">{_esc(r.get("recommendation",""))}</span></td>
        </tr>
        """
    return f"""
    <table class="rank-table fade-in">
        <thead>
            <tr>
                <th>Rank</th><th>Candidate</th><th>Overall Score</th>
                <th>Semantic</th><th>Skills</th><th>Experience</th><th>Recommendation</th>
            </tr>
        </thead>
        <tbody>{body}</tbody>
    </table>
    """


def render_insights_panel(
    results: list[dict[str, Any]],
    job_skills: list[str],
) -> str:
    if not results:
        return ""
    scores = [r["final_score"] for r in results]
    avg = sum(scores) / len(scores)
    top3 = ", ".join(r["candidate_name"] for r in results[:3])

    all_matched: dict[str, int] = {}
    all_missing: dict[str, int] = {}
    for r in results:
        for s in r.get("matched_skills", []):
            all_matched[s] = all_matched.get(s, 0) + 1
        for s in r.get("missing_skills", []):
            all_missing[s] = all_missing.get(s, 0) + 1

    common_skill = max(all_matched, key=all_matched.get).title() if all_matched else "N/A"
    missing_skill = max(all_missing, key=all_missing.get).title() if all_missing else "N/A"
    rec = f"Interview the Top {min(3, len(results))} Candidates: {top3}"

    return f"""
    <div class="insights-panel slide-up">
        <h3>🤖 AI Recruiter Insights</h3>
        <div class="insights-grid">
            <div class="insight-item"><div class="label">Total Candidates</div><div class="value">{len(results)}</div></div>
            <div class="insight-item"><div class="label">Average Match Score</div><div class="value">{avg:.1f}</div></div>
            <div class="insight-item"><div class="label">Highest Match Score</div><div class="value">{max(scores):.1f}</div></div>
            <div class="insight-item"><div class="label">Most Common Skill</div><div class="value">{_esc(common_skill)}</div></div>
            <div class="insight-item"><div class="label">Most Missing Skill</div><div class="value">{_esc(missing_skill)}</div></div>
            <div class="insight-item"><div class="label">Top Candidate</div><div class="value">{_esc(results[0]["candidate_name"])}</div></div>
        </div>
        <div class="insight-rec">💡 <strong>Recommendation:</strong> {_esc(rec)}</div>
    </div>
    """


def render_processing_steps(active_idx: int, done: bool = False) -> str:
    steps = [
        "Analyzing Job Description...",
        "Extracting Resume Data...",
        "Generating Embeddings...",
        "Calculating Semantic Similarity...",
        "Ranking Candidates...",
        "Generating AI Insights...",
    ]
    html_steps = ""
    for i, step in enumerate(steps):
        if done or i < active_idx:
            cls, icon = "done", "✓"
        elif i == active_idx:
            cls, icon = "active", "◉"
        else:
            cls, icon = "", "○"
        html_steps += f'<div class="process-step {cls}"><span class="step-icon">{icon}</span>{_esc(step)}</div>'
    if done:
        html_steps += '<div class="process-step done"><span class="step-icon">✓</span>Done</div>'
    return f'<div class="process-steps glass" style="padding:1.25rem;margin:1rem 0">{html_steps}</div>'


def render_footer() -> str:
    techs = ["Python", "Streamlit", "Sentence Transformers", "FAISS", "Scikit-learn"]
    chips = "".join(f'<span class="tech-chip">{t}</span>' for t in techs)
    return f"""
    <div class="footer">
        <p>Built with</p>
        <div class="tech-chips">{chips}</div>
    </div>
    """
