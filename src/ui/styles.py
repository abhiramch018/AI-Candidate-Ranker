"""Enterprise dark glassmorphism theme for Streamlit."""

from __future__ import annotations

import streamlit as st


def get_css() -> str:
    """Return raw CSS string (no HTML wrapper tags)."""
    return """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0B1120;
    --card: #111827;
    --card-hover: #1a2332;
    --primary: #3B82F6;
    --primary-glow: rgba(59, 130, 246, 0.35);
    --gradient: linear-gradient(135deg, #3B82F6, #8B5CF6);
    --success: #22C55E;
    --warning: #F59E0B;
    --danger: #EF4444;
    --text: #FFFFFF;
    --muted: #9CA3AF;
    --border: rgba(255, 255, 255, 0.08);
    --glass: rgba(17, 24, 39, 0.72);
    --glass-strong: rgba(17, 24, 39, 0.92);
    --radius: 1rem;
    --radius-2xl: 1.25rem;
    --shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    --font: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Streamlit overrides */
.stApp {
    background: var(--bg) !important;
    color: var(--text);
    font-family: var(--font) !important;
}
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { display: none !important; }
[data-testid="stAppViewContainer"] > .main { padding-top: 0 !important; }
.block-container {
    padding: 0 2rem 3rem !important;
    max-width: 1280px !important;
}
.stDeployButton { display: none; }

/* Typography */
.gradient-text {
    background: var(--gradient);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.muted { color: var(--muted); }

/* Glass cards */
.glass {
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: var(--radius-2xl);
    box-shadow: var(--shadow);
    transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
}
.glass:hover { border-color: rgba(59, 130, 246, 0.3); }
.glass-strong {
    background: var(--glass-strong);
    backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    border-radius: var(--radius-2xl);
    box-shadow: var(--shadow);
}
.glow-primary { box-shadow: 0 0 24px var(--primary-glow); }

/* Animations */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes slideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 16px var(--primary-glow); }
    50%      { box-shadow: 0 0 28px rgba(139, 92, 246, 0.45); }
}
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
.fade-in  { animation: fadeIn 0.5s ease forwards; }
.slide-up { animation: slideUp 0.6s ease forwards; }
.hover-lift { transition: transform 0.2s ease; }
.hover-lift:hover { transform: translateY(-3px); }

/* Navbar */
.nav-bar {
    position: sticky; top: 0; z-index: 999;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.85rem 2rem;
    background: var(--glass-strong);
    backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border);
    margin: 0 -2rem 1.5rem;
}
.nav-brand { display: flex; flex-direction: column; gap: 0.1rem; }
.nav-title { font-size: 1.05rem; font-weight: 700; color: var(--text); margin: 0; }
.nav-sub   { font-size: 0.72rem; color: var(--muted); margin: 0; }
.nav-actions { display: flex; align-items: center; gap: 1.25rem; }
.nav-link {
    font-size: 0.82rem; color: var(--muted); cursor: pointer;
    transition: color 0.2s;
}
.nav-link:hover { color: var(--text); }
.nav-avatar {
    width: 32px; height: 32px; border-radius: 50%;
    background: var(--gradient);
    display: flex; align-items: center; justify-content: center;
    font-size: 0.75rem; font-weight: 700; color: var(--text);
}

/* Hero */
.hero {
    display: grid; grid-template-columns: 1.2fr 0.8fr; gap: 2rem;
    padding: 2rem 2.25rem; margin-bottom: 1.75rem;
    background: var(--glass);
    border: 1px solid var(--border);
    border-radius: var(--radius-2xl);
    position: relative; overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: linear-gradient(135deg, rgba(59,130,246,0.08), rgba(139,92,246,0.06));
    animation: shimmer 8s linear infinite;
    background-size: 200% 100%;
    pointer-events: none;
}
.hero-badge {
    display: inline-block; padding: 0.3rem 0.75rem;
    border-radius: 999px; font-size: 0.72rem; font-weight: 600;
    background: rgba(59,130,246,0.15); color: var(--primary);
    border: 1px solid rgba(59,130,246,0.25);
    margin-bottom: 0.85rem;
}
.hero h1 { font-size: 2.1rem; font-weight: 800; margin: 0 0 0.75rem; line-height: 1.2; }
.hero p  { font-size: 0.92rem; color: var(--muted); line-height: 1.65; margin: 0 0 1.25rem; max-width: 520px; }
.hero-visual {
    display: flex; align-items: center; justify-content: center;
    position: relative;
}
.hero-orb {
    width: 200px; height: 200px; border-radius: 50%;
    background: var(--gradient);
    opacity: 0.15; filter: blur(40px);
    position: absolute;
}
.hero-icon-wrap {
    width: 140px; height: 140px; border-radius: var(--radius-2xl);
    background: var(--glass-strong);
    border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: center;
    font-size: 3.5rem;
    animation: pulse-glow 3s ease infinite;
}

/* Upload cards */
.upload-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.25rem; margin-bottom: 1.25rem; }
.upload-card {
    padding: 1.5rem; border-radius: var(--radius-2xl);
    background: var(--glass); border: 1px solid var(--border);
    transition: border-color 0.25s, box-shadow 0.25s;
}
.upload-card:hover { border-color: var(--primary); box-shadow: 0 0 20px var(--primary-glow); }
.upload-card h3 { font-size: 1rem; font-weight: 600; margin: 0 0 0.35rem; }
.upload-card .formats { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.75rem; }
.file-chip {
    display: inline-flex; align-items: center; gap: 0.4rem;
    padding: 0.3rem 0.7rem; margin: 0.2rem;
    border-radius: 999px; font-size: 0.75rem;
    background: rgba(59,130,246,0.12); color: var(--primary);
    border: 1px solid rgba(59,130,246,0.2);
}

/* KPI cards */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
.kpi-card {
    padding: 1.25rem; border-radius: var(--radius-2xl);
    background: var(--glass); border: 1px solid var(--border);
}
.kpi-card .kpi-label { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.35rem; }
.kpi-card .kpi-value { font-size: 1.75rem; font-weight: 800; color: var(--text); }
.kpi-card .kpi-trend { font-size: 0.72rem; color: var(--success); margin-top: 0.25rem; }

/* Best match */
.best-match {
    padding: 1.75rem; margin-bottom: 1.5rem;
    border-radius: var(--radius-2xl);
    background: var(--glass-strong);
    border: 1px solid rgba(59,130,246,0.2);
    box-shadow: 0 0 32px var(--primary-glow);
}
.best-match-header { font-size: 0.85rem; font-weight: 600; color: var(--warning); margin-bottom: 1rem; }
.best-match-body { display: grid; grid-template-columns: auto 1fr auto; gap: 1.5rem; align-items: start; }
.avatar {
    width: 56px; height: 56px; border-radius: 50%;
    background: var(--gradient);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.25rem; font-weight: 700; color: var(--text);
}
.badge {
    display: inline-block; padding: 0.2rem 0.6rem;
    border-radius: 999px; font-size: 0.7rem; font-weight: 600;
}
.badge-success { background: rgba(34,197,94,0.15); color: var(--success); border: 1px solid rgba(34,197,94,0.3); }
.badge-warning { background: rgba(245,158,11,0.15); color: var(--warning); border: 1px solid rgba(245,158,11,0.3); }
.badge-danger  { background: rgba(239,68,68,0.15); color: var(--danger);  border: 1px solid rgba(239,68,68,0.3); }
.badge-primary { background: rgba(59,130,246,0.15); color: var(--primary); border: 1px solid rgba(59,130,246,0.3); }
.badge-gold    { background: rgba(245,158,11,0.2); color: #FBBF24; border: 1px solid rgba(251,191,36,0.4); }
.skill-tag {
    display: inline-block; padding: 0.2rem 0.55rem; margin: 0.15rem;
    border-radius: 6px; font-size: 0.72rem;
    background: rgba(59,130,246,0.1); color: var(--primary);
}
.skill-tag-missing {
    background: rgba(239,68,68,0.1); color: var(--danger);
}
.score-ring {
    width: 80px; height: 80px; position: relative;
    display: flex; align-items: center; justify-content: center;
}
.score-ring svg { transform: rotate(-90deg); }
.score-ring .score-num {
    position: absolute; font-size: 1.1rem; font-weight: 800;
}

/* Ranking table */
.rank-table { width: 100%; border-collapse: separate; border-spacing: 0 0.5rem; }
.rank-table th {
    text-align: left; font-size: 0.72rem; font-weight: 600;
    color: var(--muted); padding: 0.5rem 0.75rem; text-transform: uppercase;
    letter-spacing: 0.04em;
}
.rank-table td {
    padding: 0.85rem 0.75rem; font-size: 0.85rem;
    background: var(--glass); border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
}
.rank-table tr td:first-child { border-left: 1px solid var(--border); border-radius: var(--radius) 0 0 var(--radius); }
.rank-table tr td:last-child  { border-right: 1px solid var(--border); border-radius: 0 var(--radius) var(--radius) 0; }
.rank-table tr:hover td { background: var(--card-hover); }
.rank-gold td { border-color: rgba(251,191,36,0.3) !important; }
.progress-bar {
    height: 6px; border-radius: 999px; background: rgba(255,255,255,0.06);
    overflow: hidden; margin-top: 0.3rem;
}
.progress-fill {
    height: 100%; border-radius: 999px;
    background: var(--gradient);
    transition: width 0.8s ease;
}

/* AI Insights */
.insights-panel {
    padding: 1.5rem; margin: 1.5rem 0;
    border-radius: var(--radius-2xl);
    background: var(--glass);
    border: 1px solid rgba(139,92,246,0.2);
}
.insights-panel h3 { font-size: 1rem; font-weight: 700; margin: 0 0 1rem; }
.insights-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.insight-item .label { font-size: 0.72rem; color: var(--muted); }
.insight-item .value { font-size: 1rem; font-weight: 600; margin-top: 0.15rem; }
.insight-rec {
    margin-top: 1rem; padding: 0.85rem 1rem;
    border-radius: var(--radius); font-size: 0.88rem;
    background: rgba(59,130,246,0.08); border: 1px solid rgba(59,130,246,0.15);
    color: var(--text);
}

/* Export & Footer */
.export-card {
    padding: 1.5rem; border-radius: var(--radius-2xl);
    background: var(--glass); border: 1px solid var(--border);
    margin: 1.5rem 0;
}
.export-card h3 { font-size: 1rem; font-weight: 600; margin: 0 0 1rem; }
.footer {
    text-align: center; padding: 2rem 0 1rem;
    border-top: 1px solid var(--border); margin-top: 2rem;
}
.footer p { font-size: 0.78rem; color: var(--muted); margin-bottom: 0.75rem; }
.tech-chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.5rem; }
.tech-chip {
    padding: 0.3rem 0.75rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 500;
    background: var(--card); border: 1px solid var(--border); color: var(--muted);
}

/* Processing steps */
.process-steps { padding: 1rem 0; }
.process-step {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.45rem 0; font-size: 0.85rem; color: var(--muted);
    transition: color 0.3s;
}
.process-step.active { color: var(--primary); font-weight: 600; }
.process-step.done   { color: var(--success); }
.process-step .step-icon { width: 20px; text-align: center; }

/* File uploader */
div[data-testid="stFileUploader"] {
    background: transparent !important;
}
div[data-testid="stFileUploader"] section {
    background: rgba(17,24,39,0.5) !important;
    border: 1px dashed rgba(59,130,246,0.3) !important;
    border-radius: var(--radius) !important;
    padding: 0.75rem !important;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: var(--primary) !important;
}
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] small { color: var(--muted) !important; }

/* Rank button */
div.rank-btn-wrap button {
    background: var(--gradient) !important;
    color: var(--text) !important;
    border: none !important;
    border-radius: var(--radius-2xl) !important;
    padding: 0.75rem 2.5rem !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    font-family: var(--font) !important;
    letter-spacing: 0.02em;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 20px var(--primary-glow) !important;
}
div.rank-btn-wrap button:hover {
    transform: scale(1.03) !important;
    box-shadow: 0 6px 28px rgba(139,92,246,0.4) !important;
}

/* Export buttons */
div.export-btn button {
    background: var(--card) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    font-size: 0.82rem !important;
    font-family: var(--font) !important;
    transition: border-color 0.2s, background 0.2s !important;
}
div.export-btn button:hover {
    border-color: var(--primary) !important;
    background: var(--card-hover) !important;
}

/* Filter inputs */
div[data-testid="stTextInput"] input,
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: var(--card) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    border-radius: var(--radius) !important;
    font-family: var(--font) !important;
}
div[data-testid="stTextInput"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
}

/* Section headings */
.section-heading {
    font-size: 1.1rem; font-weight: 700;
    color: var(--text); margin: 1.5rem 0 1rem;
}

/* Dialog */
div[data-testid="stDialog"] {
    background: var(--glass-strong) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-2xl) !important;
    backdrop-filter: blur(20px) !important;
}
div[data-testid="stDialog"] h2 { color: var(--text) !important; }

/* Responsive */
@media (max-width: 900px) {
    .hero { grid-template-columns: 1fr; }
    .hero-visual { display: none; }
    .upload-grid, .kpi-grid, .insights-grid { grid-template-columns: 1fr; }
    .best-match-body { grid-template-columns: 1fr; }
}
"""


def inject_global_styles() -> None:
    """Inject global CSS into the Streamlit page."""
    st.markdown(f"<style>{get_css()}</style>", unsafe_allow_html=True)


def inject_html(html: str) -> None:
    """Render an HTML fragment."""
    st.markdown(html, unsafe_allow_html=True)
