"""Embedding generation and FAISS-based semantic similarity search.

Key upgrade (v2):
- Multi-section embeddings: summary, career history, projects
- Weighted semantic score from three separate similarity measurements
- All candidates encoded in a single batched call to avoid duplicate work
- FAISS IndexFlatIP on L2-normalized vectors = cosine similarity
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# Semantic section weights -- must sum to 1.0
# Required calibration:
#   Career History: 50%
#   Summary:        30%
#   Projects:       20%
_SECTION_WEIGHTS = {
    "career":   0.50,
    "summary":  0.30,
    "projects": 0.20,
}


def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    """Load and return a SentenceTransformer model (cached by the Streamlit caller)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(model_name, cache_folder=str(MODELS_DIR))


def encode_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """
    Batch-encode texts into L2-normalized embedding vectors.

    Returns array of shape (n_texts, embedding_dim).
    Empty strings are replaced with a placeholder to avoid model errors.
    """
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)

    # Replace empty/whitespace strings with a neutral placeholder
    safe_texts = [t.strip() if t.strip() else "no information" for t in texts]
    embeddings = model.encode(safe_texts, show_progress_bar=False, convert_to_numpy=True)
    return normalize(embeddings, norm="l2").astype(np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index on L2-normalized vectors.

    Inner product on unit-normalized vectors == cosine similarity.
    """
    if embeddings.size == 0 or embeddings.ndim < 2:
        raise ValueError("Cannot build FAISS index from empty embeddings.")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def search_similarity(
    index: faiss.IndexFlatIP,
    query_embedding: np.ndarray,
    k: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index for the top-k most similar vectors.

    Returns (scores, indices) arrays of length k.
    """
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    query_embedding = query_embedding.astype(np.float32)
    n_total = index.ntotal
    k = min(k or n_total, n_total)

    scores, indices = index.search(query_embedding, k)
    return scores[0], indices[0]


# ---------------------------------------------------------------------------
# Section-text builders (pure functions, no model calls)
# ---------------------------------------------------------------------------

def _jd_summary_text(job: dict[str, Any]) -> str:
    """Combine JD raw text sections that describe the role broadly."""
    parts: list[str] = []
    if job.get("raw_text"):
        parts.append(job["raw_text"][:1500])
    return " ".join(parts)


def _jd_career_text(job: dict[str, Any]) -> str:
    """Build JD career/evidence reference text (responsibilities + requirement context)."""
    parts: list[str] = []
    if job.get("responsibilities"):
        parts.append(" ".join(job["responsibilities"]))
    if job.get("required_skills"):
        parts.append("Required Skills: " + ", ".join(job["required_skills"]))
    if job.get("experience_years") is not None:
        parts.append(f"Minimum {job['experience_years']} years experience.")
    return " ".join(parts)[:1200]


def _jd_projects_text(job: dict[str, Any]) -> str:
    """Combine JD responsibilities as the reference for project/experience matching."""
    resp = job.get("responsibilities", [])
    return " ".join(resp)[:800] if resp else ""


def _candidate_summary_text(resume: dict[str, Any]) -> str:
    """Candidate headline + summary paragraph."""
    parts = []
    if resume.get("headline"):
        parts.append(resume["headline"])
    if resume.get("summary"):
        parts.append(resume["summary"])
    # Fall back to experience text if no summary exists
    if not parts and resume.get("experience_text"):
        parts.append(resume["experience_text"][:400])
    return " ".join(parts)


def _candidate_career_text(resume: dict[str, Any]) -> str:
    """Candidate career history text with fallback to experience text."""
    history = resume.get("career_history", [])
    if history:
        return " ".join(str(h) for h in history)[:1400]
    return str(resume.get("experience_text", ""))[:1400]


def _candidate_projects_text(resume: dict[str, Any]) -> str:
    """Project-only embedding text; avoids a giant mixed blob."""
    parts = resume.get("projects", [])
    return " ".join(str(p) for p in parts)[:1000]


# ---------------------------------------------------------------------------
# Main entry point — multi-section weighted semantic similarity
# ---------------------------------------------------------------------------

def compute_semantic_similarities(
    model: SentenceTransformer,
    job_text: str,
    resume_texts: list[str],
    job: dict[str, Any] | None = None,
    resumes: list[dict[str, Any]] | None = None,
) -> list[float]:
    """
    Compute a weighted multi-section semantic similarity score for every candidate.

    When job/resumes dicts are provided, encodes three sections separately:
      • Career history (weight 0.50) — strongest evidence of practical relevance
      • Summary        (weight 0.30) — profile/JD intent alignment
      • Projects       (weight 0.20) — project-level overlap

    Falls back to a single full-text embedding if dicts are not supplied
    (backward-compatible path).

    All texts are encoded in two batched calls (one for JD sections,
    one for candidate sections) — no duplicate embeddings.
    """
    if not resume_texts:
        return []

    # ── Backward-compatible path (raw text only) ─────────────────────────────
    if job is None or resumes is None:
        return _single_text_similarity(model, job_text, resume_texts)

    n = len(resumes)

    # ── Build section texts for JD and every candidate ───────────────────────
    jd_summary = _jd_summary_text(job)
    jd_career = _jd_career_text(job)
    jd_projects = _jd_projects_text(job)

    cand_summaries = [_candidate_summary_text(r) for r in resumes]
    cand_careers = [_candidate_career_text(r) for r in resumes]
    cand_projects = [_candidate_projects_text(r) for r in resumes]

    # ── Encode all texts in three batched calls (one per section) ─────────────
    # Each call encodes [jd_section, cand_1, cand_2, ..., cand_n] together.

    # Section 1: Summary
    summary_embs  = encode_texts(model, [jd_summary]  + cand_summaries)
    jd_sum_emb, cand_sum_embs  = summary_embs[0],  summary_embs[1:]

    # Section 2: Career history
    career_embs = encode_texts(model, [jd_career] + cand_careers)
    jd_car_emb, cand_car_embs = career_embs[0], career_embs[1:]

    # Section 3: Projects / experience
    proj_embs     = encode_texts(model, [jd_projects] + cand_projects)
    jd_pr_emb,  cand_pr_embs   = proj_embs[0],     proj_embs[1:]

    # ── Compute cosine similarity per section via dot product (vectors are L2-normalized)
    def _cosine(jd_vec: np.ndarray, cand_mat: np.ndarray) -> np.ndarray:
        """Cosine similarity: JD vector (D,) vs candidate matrix (N, D) → (N,)."""
        sims = cand_mat @ jd_vec                        # shape (N,)
        # Cosine on L2-normalized vectors is already in [-1, 1]; map to [0, 1]
        return np.clip((sims + 1.0) / 2.0, 0.0, 1.0)

    sim_summary = _cosine(jd_sum_emb, cand_sum_embs)
    sim_career = _cosine(jd_car_emb, cand_car_embs)
    sim_projects = _cosine(jd_pr_emb,  cand_pr_embs)

    # ── Weighted combination ──────────────────────────────────────────────────
    w = _SECTION_WEIGHTS
    weighted = (
        w["career"] * sim_career
        + w["summary"] * sim_summary
        + w["projects"] * sim_projects
    )

    return weighted.tolist()


def _single_text_similarity(
    model: SentenceTransformer,
    job_text: str,
    resume_texts: list[str],
) -> list[float]:
    """
    Fallback single-text cosine similarity using FAISS.
    Kept for backward compatibility when callers don't pass dicts.
    """
    resume_embeddings = encode_texts(model, resume_texts)
    index = build_faiss_index(resume_embeddings)

    job_embedding = encode_texts(model, [job_text])
    scores, indices = search_similarity(index, job_embedding[0], k=len(resume_texts))

    result = [0.0] * len(resume_texts)
    for score, idx in zip(scores, indices):
        if 0 <= idx < len(resume_texts):
            result[idx] = float(max(0.0, min(1.0, (score + 1) / 2)))
    return result


def compute_skill_semantic_similarity(
    model: SentenceTransformer,
    job_skills: list[str],
    resume_skills: list[str],
) -> float:
    """Point-wise semantic similarity between two skill lists (for explainability)."""
    if not job_skills or not resume_skills:
        return 0.0

    embs = encode_texts(model, [", ".join(job_skills), ", ".join(resume_skills)])
    score = float(np.dot(embs[0], embs[1]))
    return max(0.0, min(1.0, (score + 1) / 2))
