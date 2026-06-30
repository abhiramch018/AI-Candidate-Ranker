"""Adaptive job-aware scoring profiles.

Classifies a parsed job description into a role archetype and returns a
deterministic weight profile that prioritises the signals recruiters care
about for that role type.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Default weights (fallback when role cannot be classified confidently)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS: dict[str, float] = {
    "semantic_similarity":   0.28,
    "skill_match":           0.25,
    "experience_match":      0.15,
    "project_match":         0.10,
    "education_match":       0.05,
    "certification_match":   0.04,
    "production_experience": 0.05,
    "career_relevance":      0.05,
    "platform_signals":      0.03,
}

# ---------------------------------------------------------------------------
# Role-specific weight profiles — each must sum to 1.0
# ---------------------------------------------------------------------------
WEIGHT_PROFILES: dict[str, dict[str, float]] = {
    "ml_engineer": {
        "semantic_similarity":   0.25,
        "skill_match":           0.30,
        "production_experience": 0.15,
        "career_relevance":      0.10,
        "experience_match":      0.10,
        "project_match":         0.05,
        "education_match":       0.02,
        "certification_match":   0.01,
        "platform_signals":      0.02,
    },
    "data_analyst": {
        "skill_match":           0.35,
        "experience_match":      0.20,
        "semantic_similarity":   0.20,
        "project_match":         0.10,
        "education_match":       0.03,
        "certification_match":   0.02,
        "platform_signals":      0.05,
        "career_relevance":      0.05,
        "production_experience": 0.00,
    },
    "research_scientist": {
        "education_match":       0.18,
        "certification_match":   0.02,
        "project_match":         0.20,
        "semantic_similarity":   0.25,
        "skill_match":           0.20,
        "experience_match":      0.10,
        "platform_signals":      0.05,
        "career_relevance":      0.05,
        "production_experience": 0.05,
    },
    "data_scientist": {
        "semantic_similarity":   0.22,
        "skill_match":           0.28,
        "experience_match":      0.15,
        "project_match":         0.12,
        "production_experience": 0.08,
        "career_relevance":      0.07,
        "education_match":       0.04,
        "certification_match":   0.02,
        "platform_signals":      0.02,
    },
    "backend_engineer": {
        "skill_match":           0.30,
        "experience_match":      0.20,
        "semantic_similarity":   0.20,
        "project_match":         0.12,
        "platform_signals":      0.08,
        "career_relevance":      0.05,
        "education_match":       0.03,
        "certification_match":   0.02,
        "production_experience": 0.00,
    },
}

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "ml_engineer":        "ML Engineer",
    "data_analyst":       "Data Analyst",
    "research_scientist": "Research Scientist",
    "data_scientist":     "Data Scientist",
    "backend_engineer":   "Backend Engineer",
    "general":            "General (Default)",
}

_WEIGHT_DISPLAY_NAMES: dict[str, str] = {
    "semantic_similarity":   "Semantic",
    "skill_match":           "Skills",
    "experience_match":      "Experience",
    "project_match":         "Projects",
    "education_match":       "Education",
    "certification_match":   "Certifications",
    "production_experience": "Production",
    "career_relevance":      "Career",
    "platform_signals":      "Platform",
}

# Minimum raw signal score to accept a non-default classification
_MIN_CLASSIFICATION_SCORE = 5

# Minimum gap ratio between top-1 and top-2 role scores for confident classification
_MIN_CONFIDENCE_GAP = 0.15

# ---------------------------------------------------------------------------
# Role classification signals (deterministic keyword / skill matching)
# ---------------------------------------------------------------------------
_ROLE_SIGNALS: dict[str, dict[str, tuple[str, ...]]] = {
    "ml_engineer": {
        "title": (
            "ml engineer", "machine learning engineer", "ai engineer",
            "nlp engineer", "llm engineer", "recommendation engineer",
            "search engineer", "retrieval engineer", "applied ml",
            "applied scientist", "ranking engineer",
        ),
        "skills": (
            "python", "nlp", "faiss", "pytorch", "tensorflow", "machine learning",
            "transformers", "llm", "rag", "embeddings", "vector search",
            "recommendation systems", "mlops", "semantic search",
        ),
        "responsibilities": (
            "production", "deploy", "model serving", "ranking", "retrieval",
            "recommendation", "embedding", "fine-tuning", "a/b test",
            "inference", "pipeline", "faiss", "semantic search",
        ),
    },
    "data_analyst": {
        "title": (
            "data analyst", "business analyst", "analytics analyst",
            "junior analyst", "reporting analyst", "bi analyst",
        ),
        "skills": (
            "sql", "excel", "tableau", "power bi", "powerbi", "looker",
            "data analysis", "statistics", "spss", "pandas",
        ),
        "responsibilities": (
            "dashboard", "reporting", "visualization", "excel", "tableau",
            "stakeholder", "kpi", "metrics", "insights", "ad-hoc",
        ),
    },
    "research_scientist": {
        "title": (
            "research scientist", "research engineer", "applied scientist",
            "phd", "postdoc", "research fellow", "principal scientist",
        ),
        "skills": (
            "pytorch", "tensorflow", "deep learning", "reinforcement learning",
            "computer vision", "nlp", "publications", "research",
        ),
        "responsibilities": (
            "publication", "research", "paper", "arxiv", "novel",
            "state-of-the-art", "experiment", "hypothesis", "phd",
            "benchmark", "academic",
        ),
    },
    "data_scientist": {
        "title": (
            "data scientist", "senior data scientist", "staff data scientist",
            "quantitative analyst", "statistical modeler",
        ),
        "skills": (
            "machine learning", "python", "statistics", "scikit-learn",
            "pandas", "data science", "a/b testing", "sql",
        ),
        "responsibilities": (
            "model", "predict", "feature engineering", "experiment",
            "statistical", "forecast", "classification", "regression",
        ),
    },
    "backend_engineer": {
        "title": (
            "backend engineer", "software engineer", "full stack",
            "full-stack", "api developer", "systems engineer",
            ".net developer", "java developer", "platform engineer",
        ),
        "skills": (
            "java", "go", "golang", "c#", ".net", "rest api", "microservices",
            "docker", "kubernetes", "sql", "postgresql", "redis", "kafka",
            "fastapi", "spring", "node.js",
        ),
        "responsibilities": (
            "api", "microservice", "backend", "database", "scalability",
            "latency", "distributed", "service", "architecture", "rest",
        ),
    },
}


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Ensure weights sum to 1.0 and all keys are present."""
    total = sum(weights.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: v / total for k, v in weights.items()}


for _role, _w in WEIGHT_PROFILES.items():
    WEIGHT_PROFILES[_role] = _normalize_weights(_w)

assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-9


def classify_job_role(job: dict[str, Any]) -> tuple[str, dict[str, float], float]:
    """Classify a parsed JD and return (role_key, weights, confidence).

    confidence ∈ [0, 1]:
      0   → fall back to DEFAULT_WEIGHTS (role_key = "general")
      >0  → confident enough to use the matched profile weights
    """
    text = job.get("raw_text", "").lower()
    skills = set(
        (job.get("required_skills") or []) + (job.get("preferred_skills") or [])
    )
    skills_lower = {s.lower() for s in skills}
    resp_text = " ".join(job.get("responsibilities") or []).lower()
    edu_text = " ".join(job.get("education") or []).lower()
    combined = f"{text} {resp_text} {edu_text}"

    role_scores: dict[str, float] = {}

    for role, signals in _ROLE_SIGNALS.items():
        score = 0.0
        for kw in signals["title"]:
            if kw in text:
                score += 3.0
        for kw in signals["skills"]:
            if kw in skills_lower or kw in combined:
                score += 2.0
        for kw in signals["responsibilities"]:
            if kw in resp_text or kw in text:
                score += 1.0
        role_scores[role] = score

    if not role_scores:
        return "general", dict(DEFAULT_WEIGHTS), 0.0

    ranked = sorted(role_scores.items(), key=lambda x: x[1], reverse=True)
    best_role, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < _MIN_CLASSIFICATION_SCORE:
        return "general", dict(DEFAULT_WEIGHTS), 0.0

    gap = (best_score - second_score) / best_score if best_score > 0 else 0.0
    confidence = round(min(1.0, gap), 2)

    if confidence < _MIN_CONFIDENCE_GAP:
        return "general", dict(DEFAULT_WEIGHTS), confidence

    return best_role, dict(WEIGHT_PROFILES[best_role]), confidence


def resolve_scoring_weights(job: dict[str, Any]) -> dict[str, float]:
    """Return active scoring weights for a job (profile or default)."""
    if (
        job.get("role_profile")
        and job.get("role_profile") != "general"
        and job.get("scoring_weights")
        and job.get("role_profile_confidence", 0.0) >= _MIN_CONFIDENCE_GAP
    ):
        return dict(job["scoring_weights"])
    return dict(DEFAULT_WEIGHTS)


def format_role_profile_line(job: dict[str, Any]) -> str:
    """Human-readable role profile line for explanations."""
    role_key = job.get("role_profile", "general")
    display = ROLE_DISPLAY_NAMES.get(role_key, role_key.replace("_", " ").title())
    confidence = job.get("role_profile_confidence", 0.0)
    if role_key == "general" or confidence < _MIN_CONFIDENCE_GAP:
        return f"- Role Profile: {ROLE_DISPLAY_NAMES['general']} (no confident role match)"
    return f"- Role Profile: {display} (confidence {confidence * 100:.0f}%)"


def format_active_weights_line(weights: dict[str, float]) -> str:
    """Compact weight breakdown for explanations."""
    parts = sorted(
        (
            f"{_WEIGHT_DISPLAY_NAMES.get(k, k)} {v * 100:.0f}%"
            for k, v in weights.items()
            if v >= 0.005
        ),
        key=lambda s: float(s.rsplit(" ", 1)[-1].rstrip("%")),
        reverse=True,
    )
    return "- Active Weights: " + ", ".join(parts)
