"""AI Candidate Ranking System – Enterprise Dashboard UI."""

from __future__ import annotations

import time

import streamlit as st

from src.dataset_loader import load_candidates
from src.embeddings import load_embedding_model
from src.extractor import extract_text_from_bytes
from src.parser import parse_job_description
from src.ranking import compute_rankings
from src.ui.components import (
    render_best_match,
    render_file_chips,
    render_footer,
    render_hero,
    render_kpi_cards,
    render_navbar,
    render_processing_steps,
    render_upload_card_header,
)

_APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --bg: #0B1120; --card: #111827; --card-hover: #1a2332;
    --primary: #3B82F6; --primary-glow: rgba(59,130,246,0.35);
    --gradient: linear-gradient(135deg, #3B82F6, #8B5CF6);
    --success: #22C55E; --warning: #F59E0B; --danger: #EF4444;
    --text: #FFFFFF; --muted: #9CA3AF; --border: rgba(255,255,255,0.08);
    --glass: rgba(17,24,39,0.72); --glass-strong: rgba(17,24,39,0.92);
    --radius: 1rem; --radius-2xl: 1.25rem;
    --shadow: 0 8px 32px rgba(0,0,0,0.35);
    --font: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background: var(--bg) !important; color: var(--text); font-family: var(--font) !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { display: none !important; }
[data-testid="stAppViewContainer"] > .main { padding-top: 0 !important; }
.block-container { padding: 0 2rem 3rem !important; max-width: 1280px !important; }
.stDeployButton { display: none; }
.gradient-text { background: var(--gradient); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; }
.muted { color: var(--muted); }
.glass { background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); border: 1px solid var(--border); border-radius: var(--radius-2xl); box-shadow: var(--shadow); transition: border-color .25s ease, box-shadow .25s ease; }
.glass:hover { border-color: rgba(59,130,246,0.3); }
.glass-strong { background: var(--glass-strong); backdrop-filter: blur(20px); border: 1px solid var(--border); border-radius: var(--radius-2xl); box-shadow: var(--shadow); }
.glow-primary { box-shadow: 0 0 24px var(--primary-glow); }
@keyframes fadeIn { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@keyframes slideUp { from { opacity:0; transform:translateY(20px); } to { opacity:1; transform:translateY(0); } }
@keyframes pulse-glow { 0%,100% { box-shadow:0 0 16px var(--primary-glow); } 50% { box-shadow:0 0 28px rgba(139,92,246,.45); } }
@keyframes shimmer { 0% { background-position:-200% 0; } 100% { background-position:200% 0; } }
.fade-in { animation: fadeIn .5s ease forwards; }
.slide-up { animation: slideUp .6s ease forwards; }
.hover-lift { transition: transform .2s ease; }
.hover-lift:hover { transform: translateY(-3px); }
.nav-bar { position:sticky; top:0; z-index:999; display:flex; align-items:center; justify-content:space-between; padding:.85rem 2rem; background:var(--glass-strong); backdrop-filter:blur(20px); border-bottom:1px solid var(--border); margin:0 -2rem 1.5rem; }
.nav-brand { display:flex; flex-direction:column; gap:.1rem; }
.nav-title { font-size:1.05rem; font-weight:700; color:var(--text); margin:0; }
.nav-sub { font-size:.72rem; color:var(--muted); margin:0; }
.nav-actions { display:flex; align-items:center; gap:1.25rem; }
.nav-link { font-size:.82rem; color:var(--muted); cursor:pointer; transition:color .2s; }
.nav-link:hover { color:var(--text); }
.nav-avatar { width:32px; height:32px; border-radius:50%; background:var(--gradient); display:flex; align-items:center; justify-content:center; font-size:.75rem; font-weight:700; color:var(--text); }
.hero { display:grid; grid-template-columns:1.2fr .8fr; gap:2rem; padding:2rem 2.25rem; margin-bottom:1.75rem; background:var(--glass); border:1px solid var(--border); border-radius:var(--radius-2xl); position:relative; overflow:hidden; }
.hero::before { content:''; position:absolute; inset:0; background:linear-gradient(135deg,rgba(59,130,246,.08),rgba(139,92,246,.06)); animation:shimmer 8s linear infinite; background-size:200% 100%; pointer-events:none; }
.hero-badge { display:inline-block; padding:.3rem .75rem; border-radius:999px; font-size:.72rem; font-weight:600; background:rgba(59,130,246,.15); color:var(--primary); border:1px solid rgba(59,130,246,.25); margin-bottom:.85rem; }
.hero h1 { font-size:2.1rem; font-weight:800; margin:0 0 .75rem; line-height:1.2; }
.hero p { font-size:.92rem; color:var(--muted); line-height:1.65; margin:0 0 1.25rem; max-width:520px; }
.hero-visual { display:flex; align-items:center; justify-content:center; position:relative; }
.hero-orb { width:200px; height:200px; border-radius:50%; background:var(--gradient); opacity:.15; filter:blur(40px); position:absolute; }
.hero-icon-wrap { width:140px; height:140px; border-radius:var(--radius-2xl); background:var(--glass-strong); border:1px solid var(--border); display:flex; align-items:center; justify-content:center; font-size:3.5rem; animation:pulse-glow 3s ease infinite; }
.upload-grid { display:grid; grid-template-columns:1fr 1fr; gap:1.25rem; margin-bottom:1.25rem; }
.upload-card { padding:1.5rem; border-radius:var(--radius-2xl); background:var(--glass); border:1px solid var(--border); transition:border-color .25s,box-shadow .25s; }
.upload-card:hover { border-color:var(--primary); box-shadow:0 0 20px var(--primary-glow); }
.upload-card h3 { font-size:1rem; font-weight:600; margin:0 0 .35rem; }
.upload-card .formats { font-size:.78rem; color:var(--muted); margin-bottom:.75rem; }
.file-chip { display:inline-flex; align-items:center; gap:.4rem; padding:.3rem .7rem; margin:.2rem; border-radius:999px; font-size:.75rem; background:rgba(59,130,246,.12); color:var(--primary); border:1px solid rgba(59,130,246,.2); }
.kpi-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin-bottom:1.5rem; }
.kpi-card { padding:1.25rem; border-radius:var(--radius-2xl); background:var(--glass); border:1px solid var(--border); }
.kpi-card .kpi-label { font-size:.78rem; color:var(--muted); margin-bottom:.35rem; }
.kpi-card .kpi-value { font-size:1.75rem; font-weight:800; color:var(--text); }
.kpi-card .kpi-trend { font-size:.72rem; color:var(--success); margin-top:.25rem; }
.best-match { padding:1.75rem; margin-bottom:1.5rem; border-radius:var(--radius-2xl); background:var(--glass-strong); border:1px solid rgba(59,130,246,.2); box-shadow:0 0 32px var(--primary-glow); }
.best-match-header { font-size:.85rem; font-weight:600; color:var(--warning); margin-bottom:1rem; }
.best-match-body { display:grid; grid-template-columns:auto 1fr auto; gap:1.5rem; align-items:start; }
.avatar { width:56px; height:56px; border-radius:50%; background:var(--gradient); display:flex; align-items:center; justify-content:center; font-size:1.25rem; font-weight:700; color:var(--text); }
.badge { display:inline-block; padding:.2rem .6rem; border-radius:999px; font-size:.7rem; font-weight:600; }
.badge-success { background:rgba(34,197,94,.15); color:var(--success); border:1px solid rgba(34,197,94,.3); }
.badge-warning { background:rgba(245,158,11,.15); color:var(--warning); border:1px solid rgba(245,158,11,.3); }
.badge-danger { background:rgba(239,68,68,.15); color:var(--danger); border:1px solid rgba(239,68,68,.3); }
.badge-primary { background:rgba(59,130,246,.15); color:var(--primary); border:1px solid rgba(59,130,246,.3); }
.badge-gold { background:rgba(245,158,11,.2); color:#FBBF24; border:1px solid rgba(251,191,36,.4); }
.skill-tag { display:inline-block; padding:.2rem .55rem; margin:.15rem; border-radius:6px; font-size:.72rem; background:rgba(59,130,246,.1); color:var(--primary); }
.skill-tag-missing { background:rgba(239,68,68,.1); color:var(--danger); }
.score-ring { width:80px; height:80px; position:relative; display:flex; align-items:center; justify-content:center; }
.score-ring svg { transform:rotate(-90deg); }
.score-ring .score-num { position:absolute; font-size:1.1rem; font-weight:800; }
.rank-table { width:100%; border-collapse:separate; border-spacing:0 .5rem; }
.rank-table th { text-align:left; font-size:.72rem; font-weight:600; color:var(--muted); padding:.5rem .75rem; text-transform:uppercase; letter-spacing:.04em; }
.rank-table td { padding:.85rem .75rem; font-size:.85rem; background:var(--glass); border-top:1px solid var(--border); border-bottom:1px solid var(--border); }
.rank-table tr td:first-child { border-left:1px solid var(--border); border-radius:var(--radius) 0 0 var(--radius); }
.rank-table tr td:last-child { border-right:1px solid var(--border); border-radius:0 var(--radius) var(--radius) 0; }
.rank-table tr:hover td { background:var(--card-hover); }
.rank-gold td { border-color:rgba(251,191,36,.3) !important; }
.progress-bar { height:6px; border-radius:999px; background:rgba(255,255,255,.06); overflow:hidden; margin-top:.3rem; }
.progress-fill { height:100%; border-radius:999px; background:var(--gradient); transition:width .8s ease; }
.insights-panel { padding:1.5rem; margin:1.5rem 0; border-radius:var(--radius-2xl); background:var(--glass); border:1px solid rgba(139,92,246,.2); }
.insights-panel h3 { font-size:1rem; font-weight:700; margin:0 0 1rem; }
.insights-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; }
.insight-item .label { font-size:.72rem; color:var(--muted); }
.insight-item .value { font-size:1rem; font-weight:600; margin-top:.15rem; }
.insight-rec { margin-top:1rem; padding:.85rem 1rem; border-radius:var(--radius); font-size:.88rem; background:rgba(59,130,246,.08); border:1px solid rgba(59,130,246,.15); color:var(--text); }
.export-card { padding:1.5rem; border-radius:var(--radius-2xl); background:var(--glass); border:1px solid var(--border); margin:1.5rem 0; }
.export-card h3 { font-size:1rem; font-weight:600; margin:0 0 1rem; }
.footer { text-align:center; padding:2rem 0 1rem; border-top:1px solid var(--border); margin-top:2rem; }
.footer p { font-size:.78rem; color:var(--muted); margin-bottom:.75rem; }
.tech-chips { display:flex; flex-wrap:wrap; justify-content:center; gap:.5rem; }
.tech-chip { padding:.3rem .75rem; border-radius:999px; font-size:.72rem; font-weight:500; background:var(--card); border:1px solid var(--border); color:var(--muted); }
.process-steps { padding:1rem 0; }
.process-step { display:flex; align-items:center; gap:.6rem; padding:.45rem 0; font-size:.85rem; color:var(--muted); transition:color .3s; }
.process-step.active { color:var(--primary); font-weight:600; }
.process-step.done { color:var(--success); }
.process-step .step-icon { width:20px; text-align:center; }
div[data-testid="stFileUploader"] { background:transparent !important; }
div[data-testid="stFileUploader"] section { background:rgba(17,24,39,.5) !important; border:1px dashed rgba(59,130,246,.3) !important; border-radius:var(--radius) !important; padding:.75rem !important; }
div[data-testid="stFileUploader"] section:hover { border-color:var(--primary) !important; }
div[data-testid="stFileUploader"] label, div[data-testid="stFileUploader"] small { color:var(--muted) !important; }
div.rank-btn-wrap button { background:var(--gradient) !important; color:var(--text) !important; border:none !important; border-radius:var(--radius-2xl) !important; padding:.75rem 2.5rem !important; font-size:1rem !important; font-weight:700 !important; font-family:var(--font) !important; letter-spacing:.02em; transition:transform .2s,box-shadow .2s !important; box-shadow:0 4px 20px var(--primary-glow) !important; }
div.rank-btn-wrap button:hover { transform:scale(1.03) !important; box-shadow:0 6px 28px rgba(139,92,246,.4) !important; }
div.export-btn button { background:var(--card) !important; color:var(--text) !important; border:1px solid var(--border) !important; border-radius:var(--radius) !important; font-size:.82rem !important; font-family:var(--font) !important; transition:border-color .2s,background .2s !important; }
div.export-btn button:hover { border-color:var(--primary) !important; background:var(--card-hover) !important; }
div[data-testid="stTextInput"] input, div[data-testid="stNumberInput"] input, div[data-testid="stSelectbox"] div[data-baseweb="select"] { background:var(--card) !important; color:var(--text) !important; border-color:var(--border) !important; border-radius:var(--radius) !important; font-family:var(--font) !important; }
div[data-testid="stTextInput"] label, div[data-testid="stNumberInput"] label, div[data-testid="stSelectbox"] label { color:var(--muted) !important; font-size:.78rem !important; }
.section-heading { font-size:1.1rem; font-weight:700; color:var(--text); margin:1.5rem 0 1rem; }
div[data-testid="stDialog"] { background:var(--glass-strong) !important; border:1px solid var(--border) !important; border-radius:var(--radius-2xl) !important; backdrop-filter:blur(20px) !important; }
div[data-testid="stDialog"] h2 { color:var(--text) !important; }
@media (max-width:900px) { .hero { grid-template-columns:1fr; } .hero-visual { display:none; } .upload-grid,.kpi-grid,.insights-grid { grid-template-columns:1fr; } .best-match-body { grid-template-columns:1fr; } }
"""


def inject_global_styles() -> None:
    """Inject global CSS into the Streamlit page."""
    st.html(f"<style>{_APP_CSS}</style>")


def inject_html(html_str: str) -> None:
    """Render an HTML fragment using st.html() for full HTML support."""
    st.html(html_str)

from src.export import (
    results_to_json_bytes,
    results_to_submission_csv_bytes,
)
from src.utils import friendly_error_message

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Candidate Ranking System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_global_styles()


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return load_embedding_model()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _run_ranking_with_steps(job_file, dataset_file, step_placeholder) -> tuple[list[dict], dict, dict]:
    """Run ranking pipeline with animated processing steps."""
    model = get_embedding_model()

    # Step 0 — parse job description
    step_placeholder.html(render_processing_steps(0))
    time.sleep(0.3)
    job_bytes = job_file.read()
    job_extracted = extract_text_from_bytes(job_file.name, job_bytes, is_job_description=True)
    job_parsed = parse_job_description(job_extracted["text"])

    # Step 1 — load candidate dataset
    step_placeholder.html(render_processing_steps(1))
    time.sleep(0.3)
    dataset_bytes = dataset_file.read()
    candidates = load_candidates(dataset_bytes, dataset_file.name)
    if not candidates:
        raise ValueError("No candidates found in the uploaded dataset file.")
    candidate_map: dict[str, dict] = {c["candidate_id"]: c for c in candidates}

    # Steps 2-3 — embed + score
    step_placeholder.html(render_processing_steps(2))
    time.sleep(0.3)
    step_placeholder.html(render_processing_steps(3))
    time.sleep(0.3)

    # Rank ALL candidates — top-100 slicing happens only at export
    results = compute_rankings(model, job_parsed, candidates)

    # Steps 4-5 — finalise
    step_placeholder.html(render_processing_steps(4))
    time.sleep(0.3)
    step_placeholder.html(render_processing_steps(5))
    time.sleep(0.3)
    step_placeholder.html(render_processing_steps(5, done=True))

    # Enrich result rows with full candidate fields for the detail drawer
    for r in results:
        cand = candidate_map.get(r.get("filename", ""), {})
        r["candidate_id"] = cand.get("candidate_id", r.get("filename", ""))
        r["education"] = cand.get("education", [])
        r["certifications"] = cand.get("certifications", [])
        r["experience_years"] = cand.get("experience_years")
        r["projects"] = cand.get("projects", [])
        r["headline"] = cand.get("headline", "")
        r["location"] = cand.get("location", "")
        r["current_company"] = cand.get("current_company", "")
        r["open_to_work"] = cand.get("open_to_work", False)
        r["github_score"] = cand.get("github_score", -1)

    return results, job_parsed, candidate_map


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    inject_html(render_navbar())
    inject_html(render_hero())

    # ── Upload Section ──
    inject_html('<p class="section-heading">Upload Documents</p>')
    up_col1, up_col2 = st.columns(2)

    with up_col1:
        inject_html(
            render_upload_card_header("📄", "Job Description", "Drag & Drop your JD file", "PDF · DOCX · TXT"),
        )
        job_file = st.file_uploader(
            "JD", type=["pdf", "docx", "txt"], key="job_uploader", label_visibility="collapsed",
        )
        if job_file:
            inject_html(f'<span class="file-chip">📎 {job_file.name}</span></div>')
        else:
            inject_html("</div>")

    with up_col2:
        inject_html(
            render_upload_card_header(
                "🗄️", "Candidate Dataset",
                "Upload candidates.jsonl or sample_candidates.json",
                "JSONL · JSON",
            )
        )
        dataset_file = st.file_uploader(
            "Dataset", type=["jsonl", "json"], key="dataset_uploader",
            label_visibility="collapsed",
        )
        if dataset_file:
            inject_html(
                f'<span class="file-chip">🗄️ {dataset_file.name}</span></div>'
            )
        else:
            inject_html("</div>")

    # ── Rank Button ──
    inject_html("<div style='text-align:center;margin:1.5rem 0'>")
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        inject_html('<div class="rank-btn-wrap">')
        rank_clicked = st.button("🚀 Rank Candidates", use_container_width=True)
        inject_html("</div>")
    inject_html("</div>")

    if rank_clicked:
        if not job_file:
            st.error("Please upload a Job Description before ranking.")
        elif not dataset_file:
            st.error("Please upload a Candidate Dataset (.jsonl or .json) before ranking.")
        else:
            step_ph = st.empty()
            try:
                results, job_parsed, candidate_map = _run_ranking_with_steps(
                    job_file, dataset_file, step_ph,
                )
            except Exception as exc:
                step_ph.empty()
                st.error(friendly_error_message(exc))
                results = None

            if results:
                st.session_state["ranking_results"] = results
                st.session_state["job_parsed"] = job_parsed
                st.session_state["candidate_map"] = candidate_map
                time.sleep(0.8)
                step_ph.empty()
                st.rerun()

    # ── Results Dashboard ──
    if "ranking_results" in st.session_state:
        results = st.session_state["ranking_results"]

        scores = [r["final_score"] for r in results]
        avg_score = sum(scores) / len(scores) if scores else 0

        inject_html(
            render_kpi_cards(len(results), results[0]["candidate_name"], max(scores), avg_score),
        )

        # Best match card
        best = {**results[0]}
        inject_html(render_best_match(best))

        # Export
        top_n = min(100, len(results))
        inject_html(
            f'<div class="export-card"><h3>Export Results &nbsp;<span style="font-size:.78rem;font-weight:400;color:var(--muted)">All {len(results)} candidates ranked · Top {top_n} in submission</span></h3></div>',
        )
        e1, e2 = st.columns(2)
        with e1:
            inject_html('<div class="export-btn">')
            st.download_button(
                "⬇️ Download submission.csv (Top 100)",
                results_to_submission_csv_bytes(results, top_n=100),
                "submission.csv", "text/csv",
                use_container_width=True,
                type="primary",
            )
            inject_html("</div>")
        with e2:
            inject_html('<div class="export-btn">')
            st.download_button(
                "🐛 Debug JSON (all candidates)",
                results_to_json_bytes(results),
                "rankings_debug.json", "application/json",
                use_container_width=True,
            )
            inject_html("</div>")

    inject_html(render_footer())


main()
