"""Candidate ranking engine - v6 (adaptive job-aware scoring).

Improvements in v6:
  1. JD role classification selects adaptive weight profiles
  2. Role profile and active weights shown in explanations
"""

from __future__ import annotations

import re
import string
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from src.embeddings import compute_semantic_similarities
from src.production_score import compute_learning_dominance_penalty, compute_production_score
from src.role_profiles import (
    DEFAULT_WEIGHTS,
    format_active_weights_line,
    format_role_profile_line,
    resolve_scoring_weights,
)
from src.utils import clamp_score, min_max_normalize, normalize_skills

# Backward-compatible alias
WEIGHTS = DEFAULT_WEIGHTS

# ---------------------------------------------------------------------------
# AI/ML skill synonym table
# ---------------------------------------------------------------------------
_SKILL_SYNONYMS: dict[str, set[str]] = {
    # Deep learning
    "tensorflow":        {"tf", "tensorflow2", "keras", "tf2"},
    "pytorch":           {"torch", "pytorch lightning"},
    "deep learning":     {"dl", "neural network", "neural networks", "ann", "dnn"},
    "keras":             {"tensorflow", "tf"},
    # LLMs / NLP
    "llm":               {"large language model", "large language models", "gpt", "chatgpt",
                          "gemini", "claude", "llama", "mistral"},
    "nlp":               {"natural language processing", "text mining", "text analytics",
                          "speech recognition", "named entity recognition", "ner"},
    "transformers":      {"huggingface", "hugging face", "bert", "gpt", "t5", "roberta",
                          "sentence transformers", "sbert"},
    "fine-tuning":       {"fine tuning", "finetuning", "lora", "qlora", "rlhf",
                          "instruction tuning", "peft"},
    "rag":               {"retrieval augmented generation", "retrieval-augmented generation"},
    # Vector search / retrieval
    "faiss":             {"vector search", "vector database", "vector db", "ann search",
                          "approximate nearest neighbor"},
    "vector search":     {"faiss", "pinecone", "weaviate", "qdrant", "chroma", "milvus"},
    "embeddings":        {"sentence embeddings", "word embeddings", "text embeddings",
                          "dense retrieval"},
    "semantic search":   {"semantic similarity", "dense retrieval", "bi-encoder"},
    "information retrieval": {"ir", "retrieval system", "search engine"},
    # Ranking / recommendation
    "recommendation systems": {"recommender systems", "collaborative filtering",
                               "matrix factorization"},
    "ranking systems":   {"learning to rank", "ltr", "ndcg", "mrr", "map"},
    "hybrid search":     {"sparse retrieval", "bm25", "dense sparse fusion"},
    # ML / Data Science
    "machine learning":  {"ml", "sklearn", "scikit-learn", "scikit learn"},
    "computer vision":   {"cv", "image recognition", "object detection",
                          "image classification", "ocr"},
    "reinforcement learning": {"rl", "dqn", "ppo", "rlhf"},
    "data science":      {"ds", "data analysis", "data analytics", "statistical modeling"},
    "mlops":             {"ml ops", "model deployment", "model serving", "kubeflow",
                          "mlflow", "bentoml"},
    # Cloud & Infra
    "aws":               {"amazon web services", "ec2", "s3", "lambda", "sagemaker"},
    "gcp":               {"google cloud", "google cloud platform", "bigquery", "vertex ai"},
    "azure":             {"microsoft azure", "azure ml"},
    "docker":            {"containerization", "containers"},
    "kubernetes":        {"k8s", "container orchestration"},
    # Languages
    "python":            {"py", "python3"},
    "javascript":        {"js", "node", "nodejs", "node.js"},
    "typescript":        {"ts"},
    "sql":               {"mysql", "postgresql", "postgres", "sqlite", "t-sql"},
    # Data Engineering
    "spark":             {"apache spark", "pyspark", "databricks"},
    "kafka":             {"apache kafka", "event streaming"},
    "airflow":           {"apache airflow", "workflow orchestration"},
    # APIs
    "fastapi":           {"fast api"},
    "rest api":          {"restful", "rest", "api development", "web api"},
}

# Reverse-lookup: alias -> canonical
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in _SKILL_SYNONYMS.items():
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL[_alias] = _canonical
    _ALIAS_TO_CANONICAL[_canonical] = _canonical

# High-value AI/ML skills -- appear in narrative context to earn bonus
_HIGH_VALUE_SKILLS: frozenset[str] = frozenset([
    "python",
    "faiss", "sentence transformers", "sentence-transformers", "sbert",
    "semantic search", "information retrieval", "recommendation system",
    "recommendation systems", "ranking system", "ranking systems",
    "embeddings", "vector search", "ndcg", "map", "mrr", "hybrid search",
    "lora", "qlora", "peft", "production ml", "production ml deployment", "production deployment",
    "retrieval", "rag", "retrieval augmented", "re-ranking", "reranking",
    "learning to rank", "dense retrieval", "sparse retrieval",
    "bm25", "elasticsearch", "opensearch", "pinecone", "milvus", "weaviate",
    "fine-tuning", "fine tuning", "model serving", "mlflow", "kubeflow",
    "a/b testing", "ab testing", "llm", "large language model", "transformer",
])


# ---------------------------------------------------------------------------
# Skill normalization helpers
# ---------------------------------------------------------------------------

def _clean_skill(skill: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    skill = skill.lower().strip()
    skill = re.sub(r"[" + re.escape(string.punctuation.replace("-", "").replace("/", "")) + r"]", " ", skill)
    return re.sub(r"\s+", " ", skill).strip()


def _canonicalize(skill: str) -> str:
    """Map a skill to its canonical synonym group representative."""
    cleaned = _clean_skill(skill)
    return _ALIAS_TO_CANONICAL.get(cleaned, cleaned)


def _normalize_skill_set(skills: list[str]) -> set[str]:
    """Return a deduplicated set of canonical skill tokens for matching."""
    result: set[str] = set()
    for s in skills:
        canonical = _canonicalize(s)
        result.add(canonical)
        if canonical in _SKILL_SYNONYMS:
            result.update(_SKILL_SYNONYMS[canonical])
    return result


# ---------------------------------------------------------------------------
# Public ranking entry point
# ---------------------------------------------------------------------------

def compute_rankings(
    model: SentenceTransformer,
    job: dict[str, Any],
    resumes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Rank all candidates against a parsed job description.

    Returns results sorted by final_score descending.
    Each result dict contains all sub-scores for UI display.
    """
    if not resumes:
        return []

    active_weights = resolve_scoring_weights(job)

    # Step 1: Multi-section semantic similarity (batched)
    resume_texts = [r["raw_text"] for r in resumes]
    semantic_scores = compute_semantic_similarities(
        model,
        job["raw_text"],
        resume_texts,
        job=job,
        resumes=resumes,
    )

    # First pass: compute all component scores
    raw_items: list[dict[str, Any]] = []
    raw_weighted_scores: list[float] = []
    for idx, resume in enumerate(resumes):
        learning_penalty = compute_learning_dominance_penalty(resume)
        semantic_raw = semantic_scores[idx] if idx < len(semantic_scores) else 0.0
        semantic_score = max(0.0, semantic_raw * (1.0 - 0.20 * learning_penalty))
        skill_score = _skill_match_score(job, resume)
        experience_score = _experience_match_score(job, resume)
        project_score = _project_match_score(job, resume)
        education_score = _education_match_score(job, resume)
        cert_score = _certification_match_score(job, resume)
        platform_score = _platform_signals_score(resume)
        prod_score, prod_explanation = compute_production_score(resume)
        career_score = _career_relevance_score(job, resume)

        sub_scores = {
            "semantic_similarity": semantic_score,
            "production_experience": prod_score,
            "skill_match": skill_score,
            "experience_match": experience_score,
            "project_match": project_score,
            "education_match": education_score,
            "certification_match": cert_score,
            "platform_signals": platform_score,
            "career_relevance": career_score,
        }
        raw_weighted = sum(
            active_weights.get(key, 0.0) * value for key, value in sub_scores.items()
        )
        raw_items.append(
            {
                "resume": resume,
                "sub_scores": sub_scores,
                "prod_explanation": prod_explanation,
                "raw_weighted": raw_weighted,
            }
        )
        raw_weighted_scores.append(raw_weighted)

    # Score spread calibration (strictly monotonic => preserves ranking order)
    calibrated_scores = _calibrate_score_distribution(raw_weighted_scores)

    # Second pass: finalize rows with calibrated scores
    results: list[dict[str, Any]] = []
    for item, final_score in zip(raw_items, calibrated_scores):
        resume = item["resume"]
        sub_scores = item["sub_scores"]
        prod_explanation = item["prod_explanation"]

        matched_required = _get_matched_required_skills(job, resume)
        missing_required = _get_missing_required_skills(job, resume)
        has_explicit_required = _jd_has_explicit_required(job)

        if has_explicit_required:
            matched_skills = matched_required
            missing_skills = missing_required
        else:
            matched_skills = _get_matched_skills(job, resume)
            missing_skills = []

        recommendation = _resolve_recommendation(
            final_score, job, resume, sub_scores
        )
        confidence = _compute_confidence(list(sub_scores.values()))

        results.append(
            {
                "candidate_name": resume["candidate_name"],
                "filename": resume.get("filename", ""),
                "role": _extract_role(resume),
                "final_score": final_score,
                "confidence_score": confidence,
                "semantic_similarity": round(sub_scores["semantic_similarity"] * 100, 1),
                "production_experience": round(sub_scores["production_experience"] * 100, 1),
                "skill_match": round(sub_scores["skill_match"] * 100, 1),
                "experience_match": round(sub_scores["experience_match"] * 100, 1),
                "education_match": round(sub_scores["education_match"] * 100, 1),
                "project_match": round(sub_scores["project_match"] * 100, 1),
                "certification_match": round(sub_scores["certification_match"] * 100, 1),
                "platform_signals": round(sub_scores["platform_signals"] * 100, 1),
                "career_relevance": round(sub_scores["career_relevance"] * 100, 1),
                "matched_skills": matched_skills,
                "missing_skills": missing_skills,
                "has_explicit_required": has_explicit_required,
                "recommendation": recommendation,
                "explanation": _build_explanation(
                    job,
                    resume,
                    matched_required,
                    missing_required,
                    sub_scores,
                    final_score=final_score,
                    recommendation=recommendation,
                    prod_explanation=prod_explanation,
                    active_weights=active_weights,
                ),
                "interview_recommendation": _interview_recommendation(final_score),
                "next_step": _next_step(final_score),
            }
        )

    results.sort(key=lambda r: r["final_score"], reverse=True)
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    return results


# ---------------------------------------------------------------------------
# Skill matching helpers
# ---------------------------------------------------------------------------

def _get_matched_skills(job: dict[str, Any], resume: dict[str, Any]) -> list[str]:
    """Return JD skill names that have a synonym match in the candidate."""
    jd_skills = job.get("required_skills", []) + job.get("preferred_skills", [])
    cand_expanded = _normalize_skill_set(resume.get("skills", []))

    matched = []
    for skill in jd_skills:
        canonical = _canonicalize(skill)
        aliases = _SKILL_SYNONYMS.get(canonical, set()) | {canonical}
        if aliases & cand_expanded:
            matched.append(skill)

    seen: set[str] = set()
    result = []
    for s in matched:
        key = _canonicalize(s)
        if key not in seen:
            seen.add(key)
            result.append(s)
    return result


def _get_missing_skills(job: dict[str, Any], resume: dict[str, Any]) -> list[str]:
    """Return JD required skills that have NO match (including synonyms) in the candidate."""
    return _get_missing_required_skills(job, resume)


def _jd_has_explicit_required(job: dict[str, Any]) -> bool:
    """True when the JD defines an explicit Required / Must Have section."""
    return bool(job.get("has_explicit_required"))


def _get_matched_required_skills(job: dict[str, Any], resume: dict[str, Any]) -> list[str]:
    """Return required JD skills that match the candidate (synonym-aware, skills list)."""
    required = job.get("required_skills", [])
    if not required:
        return []

    cand_expanded = _normalize_skill_set(resume.get("skills", []))
    matched: list[str] = []
    seen: set[str] = set()
    for skill in required:
        canonical = _canonicalize(skill)
        aliases = _SKILL_SYNONYMS.get(canonical, set()) | {canonical}
        if aliases & cand_expanded and canonical not in seen:
            seen.add(canonical)
            matched.append(skill)
    return matched


def _get_missing_required_skills(job: dict[str, Any], resume: dict[str, Any]) -> list[str]:
    """Return required JD skills with no synonym match in the candidate skills list."""
    required = job.get("required_skills", [])
    if not required:
        return []

    cand_expanded = _normalize_skill_set(resume.get("skills", []))
    missing: list[str] = []
    for skill in required:
        canonical = _canonicalize(skill)
        aliases = _SKILL_SYNONYMS.get(canonical, set()) | {canonical}
        if not (aliases & cand_expanded):
            missing.append(skill)
    return missing


def _required_skill_coverage(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """Fraction of explicit required skills matched [0, 1]. 1.0 when none are defined."""
    required = job.get("required_skills", [])
    if not required:
        return 1.0
    matched = _get_matched_required_skills(job, resume)
    return len(matched) / len(required)


def _skills_from_text(text: str) -> list[str]:
    """Fallback: extract lexicon keywords from raw JD text."""
    from src.parser import _extract_skills_from_text
    return _extract_skills_from_text(text, strict=True)


# ---------------------------------------------------------------------------
# Career relevance scoring
# ---------------------------------------------------------------------------

_ML_ROLE_PATTERNS: tuple[str, ...] = (
    "ml engineer", "machine learning engineer", "ai engineer", "data scientist",
    "recommendation engineer", "recommendation systems engineer", "search engineer",
    "nlp engineer", "llm engineer", "applied scientist", "research scientist",
    "retrieval engineer", "ranking engineer", "applied ml engineer",
    "applied ml", "machine learning scientist", "ai researcher",
)

_NON_ML_ROLE_PATTERNS: tuple[str, ...] = (
    "backend engineer", ".net developer", "dotnet developer", "frontend engineer",
    "qa engineer", "quality assurance", "project manager", "mechanical engineer",
    "accountant", "operations manager", "business analyst", "marketing manager",
    "sales manager", "hr manager", "recruiter", "devops engineer",
)

_JD_PRODUCTION_ML_SIGNALS: tuple[str, ...] = (
    "production ml", "ml pipeline", "ranking system", "recommendation system",
    "retrieval", "semantic search", "faiss", "embeddings", "fine-tuning",
    "model deployment", "a/b test", "learning to rank",
)


def _jd_expects_production_ml(job: dict[str, Any]) -> bool:
    """True when the JD narrative emphasises production ML / retrieval work."""
    text = job.get("raw_text", "").lower()
    hits = sum(1 for signal in _JD_PRODUCTION_ML_SIGNALS if signal in text)
    return hits >= 2


def _career_relevance_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """
    Score [0, 1] for how aligned the candidate's professional career is with ML/AI engineering.

    Rewards ML-focused titles and production ownership; penalises unrelated roles unless
    the JD itself is heavily production-ML oriented.
    """
    title = (
        (resume.get("current_title") or "")
        + " "
        + (resume.get("headline") or "")
        + " "
        + _extract_role(resume)
    ).lower()
    career_text = " ".join(str(x) for x in resume.get("career_history", [])).lower()
    combined = f"{title} {career_text}"

    score = 0.40
    for pattern in _ML_ROLE_PATTERNS:
        if pattern in combined:
            score += 0.12

    jd_is_ml = _jd_expects_production_ml(job)
    non_ml_penalty = 0.14 if jd_is_ml else 0.22
    for pattern in _NON_ML_ROLE_PATTERNS:
        if pattern in combined:
            score -= non_ml_penalty

    # Production ownership in career history (not summary alone)
    prod_hits = sum(
        1 for kw in (
            "shipped", "deployed", "production", "owned", "in production",
            "ranking model", "recommendation", "retrieval", "a/b test",
            "ml pipeline", "serving", "fine-tuning", "fine tuning",
        )
        if kw in career_text
    )
    score += min(0.25, prod_hits * 0.05)

    learning_penalty = compute_learning_dominance_penalty(resume)
    score *= 1.0 - 0.55 * learning_penalty

    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# High-value skill context bonus
# ---------------------------------------------------------------------------

def _high_value_context_bonus(resume: dict[str, Any]) -> float:
    """
    Bonus [0, 0.25] when high-value AI/ML skills appear in NARRATIVE context.

    Context multipliers:
      career_history : 1.5x  -- candidate shipped it
      projects       : 1.2x  -- candidate built it
      summary        : 1.0x  -- candidate claims it
      skills list    : 0.1x  -- anyone can list anything

    Bonus is capped at 0.25 regardless of signal count.
    """
    career_text  = " ".join(str(x) for x in resume.get("career_history", [])).lower()
    project_text = " ".join(str(x) for x in resume.get("projects",       [])).lower()
    summary_text = (resume.get("summary", "") + " " + resume.get("headline", "")).lower()
    skills_text  = " ".join(str(x) for x in resume.get("skills",          [])).lower()

    weighted_hits = 0.0
    for skill in _HIGH_VALUE_SKILLS:
        if skill in career_text:
            weighted_hits += 1.5
        elif skill in project_text:
            weighted_hits += 1.2
        elif skill in summary_text:
            weighted_hits += 1.0
        elif skill in skills_text:
            weighted_hits += 0.1

    # 5 unique high-value skills in career history = full bonus
    return min(0.25, weighted_hits / (5.0 * 1.5))


# ---------------------------------------------------------------------------
# Scoring sub-components
# ---------------------------------------------------------------------------

def _skill_match_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """
    Synonym-aware skill match with graduated penalty for missing required skills
    and a high-value AI/ML skill context bonus.

    Algorithm:
      1. Expand skills via synonym table.
      2. Compute required_overlap and preferred_overlap.
      3. Combine: 0.70 x required + 0.30 x preferred.
      4. Penalty for missing required skills (0-55%).
      5. Add high-value context bonus (max +0.125 added).
    """
    required  = job.get("required_skills",  [])
    preferred = job.get("preferred_skills", [])
    cand_raw  = resume.get("skills", [])

    cand_expanded = _normalize_skill_set(cand_raw)

    if not required and not preferred:
        jd_skills    = _skills_from_text(job["raw_text"])
        jd_expanded  = _normalize_skill_set(jd_skills)
        if not jd_expanded or not cand_expanded:
            return 0.0
        intersection = cand_expanded & jd_expanded
        union        = cand_expanded | jd_expanded
        base = len(intersection) / len(union) if union else 0.0
        return min(1.0, base + 0.5 * _high_value_context_bonus(resume))

    req_expanded = _normalize_skill_set(required)
    pref_expanded = _normalize_skill_set(preferred)

    def overlap(cand_set: set[str], ref_set: set[str]) -> float:
        if not ref_set:
            return 0.5
        return len(cand_set & ref_set) / len(ref_set)

    req_score = overlap(cand_expanded, req_expanded)
    pref_score = overlap(cand_expanded, pref_expanded)
    narrative_score = _narrative_skill_evidence_score(job, resume)

    # Narrative evidence is required for high-value domains; pure skill-list matches
    # should not dominate the score.
    if required and preferred:
        raw = 0.55 * req_score + 0.15 * pref_score + 0.30 * narrative_score
    elif required:
        raw = 0.65 * req_score + 0.35 * narrative_score
    else:
        raw = 0.70 * pref_score + 0.30 * narrative_score

    # Penalty for missing required skills
    if required and req_expanded:
        missing_required = req_expanded - cand_expanded
        missing_ratio    = len(missing_required) / len(req_expanded)
        if missing_ratio <= 0.25:
            raw *= 1.00
        elif missing_ratio <= 0.50:
            raw *= 0.85
        elif missing_ratio <= 0.75:
            raw *= 0.65
        else:
            raw *= 0.45

    # High-value skill context bonus (rewards narrative evidence over keyword listing)
    bonus = _high_value_context_bonus(resume)
    return min(1.0, raw + 0.35 * bonus)


def _narrative_skill_evidence_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """
    Skill evidence score from narrative sections only (summary/career/projects).

    This prevents candidates from getting a high score by listing keywords without
    demonstrating usage in professional work history.
    """
    narrative_text = " ".join(
        [
            str(resume.get("summary", "")),
            " ".join(str(x) for x in resume.get("career_history", [])),
            " ".join(str(x) for x in resume.get("projects", [])),
        ]
    ).lower()
    if not narrative_text.strip():
        return 0.0

    jd_skills = job.get("required_skills", []) + job.get("preferred_skills", [])
    if not jd_skills:
        return 0.0

    hits = 0
    for skill in jd_skills:
        canonical = _canonicalize(skill)
        aliases = _SKILL_SYNONYMS.get(canonical, set()) | {canonical}
        if any(alias in narrative_text for alias in aliases):
            hits += 1
    return hits / max(len(jd_skills), 1)


def _experience_match_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """
    Smooth experience score curve -- no binary 100% jump at minimum years.

    Calibration (example: JD requires 3 years):
      0 yrs -> 0.00  |  1 yr  -> 0.35  |  2 yrs -> 0.55  |  3 yrs -> 0.70
      4 yrs -> 0.80  |  5 yrs -> 0.88  |  6 yrs -> 0.94  |  7+ yrs -> 1.00

    Below requirement : power-law rise, reaches 0.70 exactly at requirement.
    Above requirement : diminishing-returns steps, maxing at 1.00 after +4 years.
    No requirement    : smooth step function rewarding seniority.
    """
    required_years  = job.get("experience_years")
    candidate_years = _candidate_years_of_experience(resume)

    if required_years is None:
        if candidate_years >= 8:   return 1.00
        if candidate_years >= 6:   return 0.92
        if candidate_years >= 4:   return 0.82
        if candidate_years >= 2:   return 0.68
        if candidate_years >= 1:   return 0.52
        return 0.30

    req = float(required_years)

    if candidate_years <= 0:
        return 0.0

    if candidate_years < req:
        # Power-law curve: score reaches 0.70 exactly at req
        ratio = candidate_years / req
        return round(0.70 * (ratio ** 0.65), 4)

    # At or above requirement: diminishing-returns steps above 0.70 base
    extra = candidate_years - req
    if extra >= 4:  return 1.00
    if extra >= 3:  return 0.94
    if extra >= 2:  return 0.88
    if extra >= 1:  return 0.80
    return 0.70  # exactly at requirement


def _candidate_years_of_experience(resume: dict[str, Any]) -> float:
    """Read years from profile.years_of_experience when available, else fallback."""
    profile = resume.get("profile", {})
    profile_years = None
    if isinstance(profile, dict):
        profile_years = profile.get("years_of_experience")

    for value in (profile_years, resume.get("experience_years")):
        try:
            if value is not None:
                return max(0.0, float(value))
        except (TypeError, ValueError):
            continue
    return 0.0


def _education_match_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """Score education level alignment using the candidate's degree level (0-4)."""
    resume_level = resume.get("education_level", 0)

    job_education = job.get("education", [])
    if not job_education:
        if resume_level >= 4: return 1.0
        if resume_level >= 3: return 0.85
        if resume_level >= 2: return 0.70
        return 0.50

    from src.parser import _max_degree_level
    required_level = _max_degree_level(job_education)

    if required_level == 0:
        return 0.70 if resume_level > 0 else 0.50

    if resume_level >= required_level:
        return 1.0
    if resume_level == required_level - 1:
        return 0.60
    return 0.25


def _project_match_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """Score project / hands-on relevance against JD skills and responsibilities."""
    projects = resume.get("projects", [])
    if not projects:
        return 0.15

    project_text = " ".join(projects).lower()

    ref_skills   = job.get("required_skills", []) + job.get("preferred_skills", [])
    ref_expanded = _normalize_skill_set(ref_skills)

    if ref_expanded:
        hits = sum(1 for skill in ref_expanded if skill in project_text)
        skill_hit_ratio = min(1.0, hits / max(len(ref_expanded) * 0.6, 1))
    else:
        skill_hit_ratio = 0.0

    responsibilities = job.get("responsibilities", [])
    if responsibilities:
        resp_words    = set(" ".join(responsibilities).lower().split())
        project_words = set(project_text.split())
        resp_ratio = min(1.0, len(resp_words & project_words) / max(len(resp_words) * 0.10, 1))
    else:
        resp_ratio = 0.0

    return min(1.0, 0.65 * skill_hit_ratio + 0.35 * resp_ratio)


def _certification_match_score(job: dict[str, Any], resume: dict[str, Any]) -> float:
    """Score certification relevance to JD skills and industry."""
    certifications = resume.get("certifications", [])
    if not certifications:
        return 0.0

    cert_text    = " ".join(certifications).lower()
    ref_skills   = job.get("required_skills", []) + job.get("preferred_skills", [])
    ref_expanded = _normalize_skill_set(ref_skills)

    if not ref_expanded:
        return 0.50

    hits = sum(1 for skill in ref_expanded if skill in cert_text)
    base = min(1.0, hits / len(ref_expanded))

    industry = job.get("industry", "")
    if industry and _clean_skill(industry) in cert_text:
        base = min(1.0, base + 0.20)

    return base


def _platform_signals_score(resume: dict[str, Any]) -> float:
    """
    Score platform-level signals (GitHub activity, completeness, open-to-work).
    Returns 0.50 neutral when no signals are present.
    """
    github_score  = resume.get("github_score", -1)
    completeness  = resume.get("profile_completeness", 0) or 0
    open_to_work  = resume.get("open_to_work", False)

    has_any_signal = github_score >= 0 or completeness > 0
    if not has_any_signal:
        return 0.50

    github_norm       = (github_score / 100.0) if github_score >= 0 else 0.50
    completeness_norm = completeness / 100.0
    open_bonus        = 0.20 if open_to_work else 0.0

    score = 0.50 * github_norm + 0.30 * completeness_norm + 0.20 * open_bonus
    return min(1.0, score)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _calibrate_score_distribution(raw_scores: list[float]) -> list[float]:
    """
    Spread final scores while preserving ranking order.

    Steps:
      1. Min-max normalize raw weighted scores to [0, 1]
      2. Apply monotonic curve to expand upper tail and differentiate mid candidates
      3. Map to [0, 100]
    """
    if not raw_scores:
        return []
    normalized = min_max_normalize(raw_scores)
    calibrated: list[float] = []
    for n in normalized:
        # Monotonic S-curve: keeps ordering, improves separation in 45-60 band.
        stretched = 1.0 / (1.0 + np.exp(-6.0 * (n - 0.45)))
        # Re-normalize logistic output from approx [0.063, 0.963] to [0, 1]
        stretched = (stretched - 0.063) / (0.963 - 0.063)
        stretched = max(0.0, min(1.0, stretched))
        # Keep a realistic enterprise range: avoid every top profile hitting 100.
        calibrated.append(round(clamp_score(5.0 + stretched * 90.0), 1))
    return calibrated

def _get_recommendation(score: float) -> str:
    """Map final score to a recruiter label (base tier, before gating)."""
    if score >= 90: return "Strong Hire"
    if score >= 80: return "Technical Interview Recommended"
    if score >= 70: return "Consider"
    if score >= 60: return "Screening Recommended"
    return "Not Recommended"


_RECOMMENDATION_TIERS: list[tuple[int, str]] = [
    (90, "Strong Hire"),
    (80, "Technical Interview Recommended"),
    (70, "Consider"),
    (60, "Screening Recommended"),
    (0, "Not Recommended"),
]


def _resolve_recommendation(
    final_score: float,
    job: dict[str, Any],
    resume: dict[str, Any],
    sub_scores: dict[str, float],
) -> str:
    """
    Final recommendation gated on score, required-skill coverage, and career relevance.

    High scores alone cannot produce Strong Hire when career relevance is low or
    required skills are largely unmatched.
    """
    tier_idx = next(
        i for i, (threshold, _) in enumerate(_RECOMMENDATION_TIERS)
        if final_score >= threshold
    )
    downgrades = 0

    career_relevance = sub_scores.get("career_relevance", 0.0)
    career_pct = career_relevance * 100.0
    prod = sub_scores.get("production_experience", 0.0)
    coverage = _required_skill_coverage(job, resume)
    has_explicit = _jd_has_explicit_required(job)
    missing_required = _get_missing_required_skills(job, resume)
    required = job.get("required_skills", [])

    # Career relevance gates
    if final_score >= 90 and career_pct < 30:
        downgrades = max(downgrades, 2)
    elif final_score >= 80 and career_pct < 25:
        downgrades = max(downgrades, 1)
    elif career_pct < 20 and final_score >= 70:
        downgrades = max(downgrades, 2)

    # Production evidence gates for top tiers (only when career alignment is weak)
    if final_score >= 90 and prod < 0.20 and career_pct < 50:
        downgrades = max(downgrades, 2)
    elif final_score >= 80 and prod < 0.15 and career_pct < 40:
        downgrades = max(downgrades, 1)

    # Required skill coverage gates
    if has_explicit and required:
        missing_ratio = len(missing_required) / len(required)
        if missing_ratio > 0.75:
            downgrades = max(downgrades, 2)
        elif missing_ratio > 0.50:
            downgrades = max(downgrades, 1)
        if coverage < 0.34:
            downgrades = max(downgrades, 2)
        elif coverage < 0.50 and final_score >= 80:
            downgrades = max(downgrades, 1)

    tier_idx = min(tier_idx + downgrades, len(_RECOMMENDATION_TIERS) - 1)
    return _RECOMMENDATION_TIERS[tier_idx][1]


def _get_recommendation_tier(
    score: float,
    missing_required: list[str],
    required: list[str],
) -> str:
    """
    Generate a recommendation tier label for explanations.

    Five tiers:
      Strong Hire           >= 90
      Technical Interview   >= 80
      Consider              >= 70
      Screening Recommended >= 60
      Not Recommended       <  60

    Downgrades one tier when > 50% of required skills are missing.
    """
    _TIERS = [
        (90, "Strong Hire"),
        (80, "Technical Interview Recommended"),
        (70, "Consider"),
        (60, "Screening Recommended"),
        (0, "Not Recommended"),
    ]
    tier_idx = next(i for i, (threshold, _) in enumerate(_TIERS) if score >= threshold)

    has_required  = bool(required)
    missing_ratio = len(missing_required) / len(required) if required else 0.0
    if has_required and missing_ratio > 0.50:
        tier_idx = min(tier_idx + 1, len(_TIERS) - 1)

    return _TIERS[tier_idx][1]


def _get_matched_preferred_skills(job: dict[str, Any], resume: dict[str, Any]) -> list[str]:
    """Return preferred JD skills that the candidate matches (synonym-aware)."""
    preferred     = job.get("preferred_skills", [])
    required      = set(job.get("required_skills", []))
    cand_expanded = _normalize_skill_set(resume.get("skills", []))

    matched = []
    seen: set[str] = set()
    for skill in preferred:
        if skill in required:
            continue
        canonical = _canonicalize(skill)
        aliases   = _SKILL_SYNONYMS.get(canonical, set()) | {canonical}
        if aliases & cand_expanded and canonical not in seen:
            seen.add(canonical)
            matched.append(skill)
    return matched


def _compute_confidence(scores: list[float]) -> float:
    """Confidence = consistency of sub-scores. High variance -> lower confidence."""
    if not scores:
        return 0.0
    arr  = np.array(scores, dtype=float)
    mean = float(arr.mean())
    std  = float(arr.std())
    consistency = max(0.0, 1.0 - std * 2.5)
    return round(clamp_score(mean * 100 * 0.70 + consistency * 100 * 0.30), 1)


def _extract_role(resume: dict[str, Any]) -> str:
    """Extract role title from career history."""
    history = resume.get("career_history", [])
    if history:
        first = history[0]
        if "|" in first:
            return first.split("|")[0].strip()
        return first[:65]
    exp = resume.get("experience_text", "")
    if exp:
        line = exp.splitlines()[0].strip()
        return (line.split("|")[0].strip() if "|" in line else line)[:65]
    return "Candidate"


def _interview_recommendation(score: float) -> str:
    if score >= 90:
        return "Schedule a technical interview immediately -- outstanding alignment."
    if score >= 80:
        return "Proceed to technical interview -- strong candidate."
    if score >= 70:
        return "Consider for screening interview to validate skills."
    if score >= 60:
        return "Preliminary screening call recommended before advancing."
    return "Not recommended for interview at this stage -- significant gaps identified."


def _next_step(score: float) -> str:
    if score >= 90:
        return "Fast-track: send interview invitation and notify hiring manager."
    if score >= 80:
        return "Add to shortlist and schedule technical assessment."
    if score >= 70:
        return "Compare with other candidates before deciding."
    if score >= 60:
        return "Schedule a brief phone screen to assess depth."
    return "Archive application and provide feedback if requested."


# ---------------------------------------------------------------------------
# AI Explanation Engine
# ---------------------------------------------------------------------------

def _build_explanation(
    job: dict[str, Any],
    resume: dict[str, Any],
    matched_required: list[str],
    missing_required: list[str],
    sub_scores: dict[str, float],
    final_score: float = 0.0,
    recommendation: str = "",
    prod_explanation: str = "",
    active_weights: dict[str, float] | None = None,
) -> str:
    """Generate ordered, non-contradictory recruiter-friendly explanation sections."""
    has_explicit_required = _jd_has_explicit_required(job)
    years = _candidate_years_of_experience(resume)
    req_years = job.get("experience_years")
    sem_score = sub_scores.get("semantic_similarity", 0.0)
    career_score = sub_scores.get("career_relevance", 0.0)
    education = resume.get("education", [])
    certs = resume.get("certifications", [])
    weights = active_weights or resolve_scoring_weights(job)

    sem_label = (
        "Excellent semantic alignment."
        if sem_score >= 0.75
        else "Good semantic alignment."
        if sem_score >= 0.60
        else "Moderate semantic alignment."
        if sem_score >= 0.45
        else "Limited semantic alignment."
    )

    career_pct = career_score * 100.0
    if career_pct >= 70:
        career_label = "Strong ML/AI career alignment."
    elif career_pct >= 50:
        career_label = "Moderate ML/AI career alignment."
    elif career_pct >= 30:
        career_label = "Partial ML/AI career alignment."
    else:
        career_label = "Career history is not primarily ML/AI engineering."

    lines: list[str] = [
        f"Overall Match: {final_score:.1f}%",
        format_role_profile_line(job),
        format_active_weights_line(weights),
        f"- Semantic Similarity: {sem_score * 100:.1f}% — {sem_label}",
        f"- Career Relevance: {career_pct:.1f}% — {career_label}",
    ]

    if has_explicit_required:
        required = job.get("required_skills", [])
        if not required:
            lines.append(
                "- Matched Required Skills: Required section present; "
                "no recognisable technical skills could be parsed."
            )
        elif matched_required:
            lines.append(
                "- Matched Required Skills: "
                + ", ".join(s.title() for s in matched_required[:8])
            )
        else:
            lines.append("- Matched Required Skills: No required skills matched yet.")

        if required:
            if missing_required:
                lines.append(
                    "- Missing Required Skills: "
                    + ", ".join(s.title() for s in missing_required[:8])
                )
            else:
                lines.append(
                    "- Missing Required Skills: No missing required skills. "
                    "Candidate satisfies all required technical skills."
                )
    else:
        lines.append(
            "- No explicit required skills were defined in the Job Description."
        )

    if prod_explanation:
        clean_prod = prod_explanation.strip()
        if clean_prod.startswith("🏭 "):
            clean_prod = clean_prod[2:]
        lines.append(f"- {clean_prod}")

    if req_years is not None:
        if years >= float(req_years):
            lines.append(f"- Experience: {years:.1f} years (meets {float(req_years):.1f}-year requirement).")
        else:
            lines.append(
                f"- Experience: {years:.1f} years (below {float(req_years):.1f}-year requirement)."
            )
    elif years > 0:
        lines.append(f"- Experience: {years:.1f} years.")

    if education:
        lines.append(f"- Education: {education[0]}")

    if certs:
        lines.append(f"- Certifications: {', '.join(certs[:3])}")

    lines.append(f"- Recommendation: {recommendation}.")
    return "\n".join(lines)


def _build_recruiter_summary(
    tier_label: str,
    sem_score: float,
    prod_score: float,
    sk_score: float,
    missing_required: list[str],
    required: list[str],
    years: float,
    req_years: float | None,
) -> str:
    """
    Concise non-contradictory closing paragraph.
    Every statement is backed by a computed value.
    """
    parts: list[str] = []
    has_required  = bool(required)
    missing_ratio = len(missing_required) / len(required) if required else 0.0

    if sem_score >= 0.70:
        parts.append("Profile closely aligns with the job description")
    elif sem_score >= 0.50:
        parts.append("Profile partially aligns with the job description")
    else:
        parts.append("Profile shows limited alignment with the job description")

    if has_required:
        if not missing_required:
            parts.append("and meets all core technical requirements")
        elif missing_ratio <= 0.25:
            parts.append(
                f"and covers most required skills "
                f"(missing: {', '.join(s.title() for s in missing_required[:2])})"
            )
        else:
            parts.append(
                f"but lacks {len(missing_required)} of {len(required)} required skills"
            )
    else:
        if sk_score >= 0.60:
            parts.append("with good general skill coverage")
        elif sk_score >= 0.35:
            parts.append("with partial skill coverage")
        else:
            parts.append("with limited skill overlap")

    if prod_score >= 0.55:
        parts.append("with strong production ML/AI evidence")
    elif prod_score >= 0.25:
        parts.append("with some production deployment evidence")
    else:
        parts.append("though production evidence is limited")

    if years and req_years:
        gap = req_years - years
        if gap <= 0:
            parts.append(f"and meets the {int(req_years)}-year experience requirement")
        else:
            parts.append(
                f"but is ~{abs(gap):.0f} yr(s) short of the {int(req_years)}-year requirement"
            )

    sentence = ", ".join(parts) + "."
    sentence  = sentence[0].upper() + sentence[1:]

    if "Strong Hire" in tier_label or "Technical Interview" in tier_label:
        action = "Recommended to proceed to the technical interview stage."
    elif "Consider" in tier_label:
        action = "Consider advancing to a technical screen."
    elif "Screening" in tier_label:
        action = "A preliminary screening call is recommended before advancing."
    else:
        action = "The candidate does not meet the minimum requirements for this role."

    return f"{sentence} {action}"
