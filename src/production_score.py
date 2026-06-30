"""Production Experience Scorer.

Evaluates evidence of REAL production AI/ML engineering from career history,
project descriptions, and candidate summaries — NOT from the skills list alone.

Design principles:
  - Context matters: signals in career_history / projects weigh 1.5× / 1.2×
    more than in a summary, and 7–10× more than in a skills list.
  - Each signal is counted at most once (best-context wins) to prevent
    keyword-stuffing inflating the score.
  - Negative signals penalize academic / demo-only profiles.
  - Final score is normalized to [0, 1] for integration with ranking.py.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Signal tiers — ordered by strength of production evidence
# ---------------------------------------------------------------------------

# Tier 1 — 3 points each: strong evidence of shipping production AI/ML systems
_TIER1: list[str] = [
    "production deployment",
    "deployed to production",
    "production ml",
    "ml pipeline",
    "production pipeline",
    "production system",
    "ranking system",
    "recommendation system",
    "recommender system",
    "search system",
    "information retrieval",
    "retrieval system",
    "hybrid search",
    "vector search",
    "faiss",
    "sentence transformers",
    "sentence transformer",
    "ndcg",
    "mrr",
    "a/b testing",
    "online a/b",
    "llm fine-tuning",
    "fine-tuning llm",
    "fine tuning",
    "lora",
    "qlora",
    "peft",
    "large-scale inference",
    "serving at scale",
    "offline evaluation",
    "online evaluation",
    "production ranking",
    "architecture ownership",
    "mentored engineers",
    "retrieval augmented generation",
    "rag pipeline",
    "embedding pipeline",
    "semantic search",
    "reranking",
    "re-ranking",
    "bi-encoder",
    "cross-encoder",
]

# Tier 2 — 2 points each: moderate production evidence
_TIER2: list[str] = [
    "embeddings",
    "pinecone",
    "milvus",
    "weaviate",
    "elasticsearch",
    "retrieval",
    "dense retrieval",
    "sparse retrieval",
    "real-time inference",
    "scalable",
    "production-grade",
    "end-to-end",
    "shipped",
    "launched in production",
    "deployed",
    "microservice",
    "model serving",
    "model deployment",
    "evaluation metrics",
    "precision",
    "recall",
    "latency",
    "throughput",
    "millions of users",
    "high traffic",
    "data pipeline",
    "feature store",
    "model monitoring",
    "mlops",
    "ab test",
]

# Tier 3 — 1 point each: mild supporting signals
_TIER3: list[str] = [
    "production",
    "users",
    "customers",
    "revenue",
    "engineering team",
    "cross-functional",
    "roadmap",
    "improved accuracy",
    "reduced latency",
    "optimized",
    "scaled",
    "ml model",
    "product company",
]

# ---------------------------------------------------------------------------
# Negative signals — reduce score for academic / demo / wrapper profiles
# ---------------------------------------------------------------------------
# Format: (phrase, penalty_fraction 0.0–1.0)
_NEGATIVE: list[tuple[str, float]] = [
    ("tutorial",            0.15),
    ("tutorials",           0.12),
    ("demo project",        0.15),
    ("toy project",         0.15),
    ("personal project",    0.08),
    ("side project",        0.12),
    ("coursework",          0.15),
    ("course project",      0.15),
    ("university project",  0.15),
    ("online course",       0.12),
    ("online courses",      0.12),
    ("self learner",        0.15),
    ("self-learner",        0.15),
    ("experimented with",   0.12),
    ("experimented",        0.10),
    ("played with",         0.12),
    ("trying to learn",     0.10),
    ("beginner",            0.10),
    ("learning project",    0.12),
    ("hobby project",       0.10),
    ("pet project",         0.08),
    ("bootcamp",            0.10),
    ("udemy",               0.08),
    ("coursera",            0.08),
    ("research paper",      0.12),
    ("arxiv",               0.08),
    ("kaggle",              0.08),
    ("hackathon",           0.05),
    ("langchain wrapper",   0.20),
    ("openai api wrapper",  0.20),
    ("api wrapper",         0.12),
    ("proof of concept",    0.12),
    ("prototype only",      0.15),
    ("no production",       0.25),
]

# Learning / hobby signals — used to detect profiles dominated by self-study vs. professional work
_LEARNING_PHRASES: list[str] = [
    "self learner", "self-learner", "tutorial", "tutorials", "online course", "online courses",
    "course", "courses", "demo", "side project", "experimented", "experimenting",
    "learning", "trying", "played with", "beginner", "hobby project", "pet project",
    "bootcamp", "udemy", "coursera", "small rag", "built a demo", "took online",
]

_PROFESSIONAL_CAREER_SIGNALS: list[str] = [
    "shipped", "deployed", "production", "owned", "in production", "a/b test",
    "ranking model", "recommendation", "retrieval", "ml engineer", "ml pipeline",
    "serving", "fine-tuning", "fine tuning", "mentored", "architecture",
]

# Computer Vision-only penalty: CV work with no retrieval / NLP signals
_CV_ONLY_TERMS: list[str] = [
    "image classification", "object detection",
    "image segmentation", "face recognition", "pose estimation",
]
_RETRIEVAL_NLP_TERMS: list[str] = [
    "retrieval", "nlp", "natural language", "recommendation",
    "ranking", "search", "embeddings", "transformers",
    "llm", "information retrieval", "semantic",
]

# ---------------------------------------------------------------------------
# Context weights
# Signals found in production narrative (career/projects) are far more
# authentic than the same word appearing in a skills list.
# ---------------------------------------------------------------------------
_CONTEXT_WEIGHT = {
    "career":   1.50,   # Career history — highest authenticity
    "projects": 1.20,   # Project descriptions
    "summary":  1.00,   # Profile summary / headline
    "skills":   0.15,   # Skills list alone — minimal credit
}

# Reference ceiling for normalization.
# Estimated max raw score for an elite production ML profile:
#   ~15 tier-1 hits in career context → 15 × 3 × 1.5 = 67.5
#   ~10 tier-2 hits in projects       → 10 × 2 × 1.2 = 24.0
#   Total ≈ 91.5 → use 90 as ceiling
_MAX_RAW = 90.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_production_score(resume: dict[str, Any]) -> tuple[float, str]:
    """Compute a Production Experience Score.

    Returns:
        (score, explanation_line) where score ∈ [0.0, 1.0].

    The explanation_line is a ready-to-insert string for _build_explanation().
    """
    career_text   = _career_text(resume)
    projects_text = _projects_text(resume)
    summary_text  = _summary_text(resume)
    skills_text   = _skills_text(resume)

    ctx_pairs = [
        (career_text,   _CONTEXT_WEIGHT["career"]),
        (projects_text, _CONTEXT_WEIGHT["projects"]),
        (summary_text,  _CONTEXT_WEIGHT["summary"]),
        (skills_text,   _CONTEXT_WEIGHT["skills"]),
    ]

    raw_score = 0.0
    matched: set[str] = set()

    # Score all three tiers; each signal counted at most once (best context)
    for signals, pts in [(_TIER1, 3), (_TIER2, 2), (_TIER3, 1)]:
        for signal in signals:
            pattern = re.compile(r"\b" + re.escape(signal) + r"\b", re.IGNORECASE)
            best = 0.0
            for txt, w in ctx_pairs:
                if txt and pattern.search(txt):
                    best = max(best, pts * w)
            if best:
                raw_score += best
                matched.add(signal)

    # ── Negative-signal penalties ──────────────────────────────────────────
    all_narrative = f"{career_text} {projects_text} {summary_text}".lower()

    penalty = 0.0
    for phrase, weight in _NEGATIVE:
        if phrase in all_narrative:
            penalty += weight

    # Pure CV profile with no retrieval / NLP evidence
    cv_hits  = sum(1 for t in _CV_ONLY_TERMS   if t in all_narrative)
    nlp_hits = sum(1 for t in _RETRIEVAL_NLP_TERMS if t in all_narrative)
    if cv_hits >= 2 and nlp_hits == 0:
        penalty += 0.30

    penalty = min(penalty, 0.60)   # cap penalty — even weak profiles deserve something

    # ── Normalize and apply penalty ────────────────────────────────────────
    normalized   = min(1.0, raw_score / _MAX_RAW)
    final        = max(0.0, normalized * (1.0 - penalty))

    # Reduce score when learning / hobby signals dominate over professional career evidence
    learning_penalty = compute_learning_dominance_penalty(resume)
    final = max(0.0, final * (1.0 - 0.40 * learning_penalty))

    explanation  = _explain(final, matched, resume, penalty)
    return final, explanation


def compute_learning_dominance_penalty(resume: dict[str, Any]) -> float:
    """Return [0, 1] penalty when self-study / demo signals outweigh professional evidence."""
    career   = _career_text(resume).lower()
    projects = _projects_text(resume).lower()
    summary  = _summary_text(resume).lower()

    learning_hits = 0.0
    for phrase in _LEARNING_PHRASES:
        if phrase in career:
            learning_hits += 2.0
        elif phrase in projects:
            learning_hits += 1.5
        elif phrase in summary:
            learning_hits += 1.0

    professional_in_career = sum(
        1 for signal in _PROFESSIONAL_CAREER_SIGNALS if signal in career
    )

    if professional_in_career >= 3:
        return min(0.15, learning_hits * 0.02)

    if learning_hits >= 4.0 and professional_in_career == 0:
        return 0.50
    if learning_hits >= 2.0 and professional_in_career <= 1:
        return 0.30
    return min(0.35, learning_hits * 0.06)


# ---------------------------------------------------------------------------
# Explanation builder
# ---------------------------------------------------------------------------

def _explain(
    score: float,
    matched: set[str],
    resume: dict[str, Any],
    penalty: float,
) -> str:
    """Generate the production experience explanation line."""
    pct = round(score * 100, 1)

    # Quality band
    if score >= 0.75:
        band = "Built and shipped production AI/ML systems with strong engineering depth"
    elif score >= 0.55:
        band = "Solid evidence of production deployment and real-world ML engineering"
    elif score >= 0.35:
        band = "Some production indicators present but limited depth of evidence"
    elif score >= 0.15:
        band = "Mostly academic, demo, or tutorial-level AI work"
    else:
        band = "No clear evidence of production AI/ML deployment found"

    # Highlight most impactful matched signals (tier-1 first)
    highlights = [s for s in _TIER1 if s in matched][:4]
    if not highlights:
        highlights = [s for s in _TIER2 if s in matched][:4]

    parts: list[str] = []
    if highlights:
        parts.append(f"evidence of {', '.join(s.title() for s in highlights)}")

    history = resume.get("career_history", [])
    if history and score >= 0.30:
        snippet = str(history[0])[:75].rstrip(".")
        parts.append(f"recent role: {snippet}")

    if penalty > 0.20:
        parts.append("penalty applied for academic/demo signals")

    detail = band
    if parts:
        detail += f". {'; '.join(p[0].upper() + p[1:] for p in parts)}"

    return f"🏭 Production Experience: {pct}% — {detail}."


# ---------------------------------------------------------------------------
# Text extraction helpers (pure functions — no model calls)
# ---------------------------------------------------------------------------

def _career_text(resume: dict[str, Any]) -> str:
    history  = resume.get("career_history") or []
    exp_text = resume.get("experience_text") or ""
    return (" ".join(str(x) for x in history) + " " + exp_text).strip()


def _projects_text(resume: dict[str, Any]) -> str:
    projects = resume.get("projects") or []
    return " ".join(str(x) for x in projects).strip()


def _summary_text(resume: dict[str, Any]) -> str:
    return (
        (resume.get("headline") or "") + " " +
        (resume.get("summary")  or "")
    ).strip()


def _skills_text(resume: dict[str, Any]) -> str:
    skills = resume.get("skills") or []
    return " ".join(str(s) for s in skills).strip()
