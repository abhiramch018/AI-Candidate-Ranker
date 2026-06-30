"""Rule-based parsing of job descriptions and resumes."""

from __future__ import annotations

import re
from typing import Any

from src.utils import normalize_skills, parse_career_years_from_history, parse_years_of_experience
from src.role_profiles import classify_job_role

# Curated tech skills lexicon (~200 common skills)
SKILLS_LEXICON: list[str] = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "sql", "nosql",
    "html", "css", "react", "angular", "vue", "node.js", "nodejs", "django", "flask",
    "fastapi", "spring", "spring boot", ".net", "asp.net", "express", "next.js",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas", "numpy",
    "scipy", "matplotlib", "seaborn", "plotly", "tableau", "power bi", "powerbi",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "data science", "data analysis", "data engineering",
    "data warehousing", "etl", "elt", "big data", "hadoop", "spark", "pyspark",
    "kafka", "airflow", "dbt", "snowflake", "databricks", "aws", "azure", "gcp",
    "google cloud", "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins",
    "ci/cd", "git", "github", "gitlab", "linux", "unix", "bash", "shell scripting",
    "rest api", "graphql", "microservices", "api development", "mongodb", "postgresql",
    "mysql", "redis", "elasticsearch", "dynamodb", "cassandra", "oracle",
    "sql server", "sqlite", "firebase", "supabase", "neo4j", "vector database",
    "faiss", "pinecone", "weaviate", "langchain", "llm", "generative ai",
    "openai", "hugging face", "transformers", "sentence transformers", "sentence-transformers",
    "bert", "gpt", "rag",
    "mlops", "model deployment", "feature engineering", "a/b testing",
    "statistics", "probability", "linear algebra", "optimization",
    "agile", "scrum", "jira", "confluence", "devops", "sre",
    "selenium", "pytest", "unit testing", "integration testing",
    "cybersecurity", "networking", "cloud computing", "serverless",
    "lambda", "ec2", "s3", "iam", "vpc", "cloudformation",
    "excel", "vba", "spss", "sas", "stata", "looker", "qlik",
    "sap", "salesforce", "servicenow", "workday", "erp", "crm",
    "blockchain", "solidity", "web3", "iot", "embedded systems",
    "android", "ios", "flutter", "react native", "xamarin",
    "ui/ux", "figma", "sketch", "adobe xd", "wireframing",
    "project management", "product management", "business analysis",
    "stakeholder management", "requirements gathering",
    "communication", "leadership", "teamwork", "collaboration",
    "problem solving", "critical thinking", "time management",
    "presentation skills", "mentoring", "cross-functional",
    "customer service", "negotiation", "analytical skills",
    "attention to detail", "adaptability", "creativity",
    "public speaking", "conflict resolution", "emotional intelligence",
]

SOFT_SKILLS: list[str] = [
    "communication", "leadership", "teamwork", "collaboration",
    "problem solving", "critical thinking", "time management",
    "presentation skills", "mentoring", "cross-functional",
    "customer service", "negotiation", "analytical skills",
    "attention to detail", "adaptability", "creativity",
    "public speaking", "conflict resolution", "emotional intelligence",
    "interpersonal skills", "organizational skills", "decision making",
]

INDUSTRY_KEYWORDS: dict[str, list[str]] = {
    "fintech": ["fintech", "financial services", "banking", "payments", "trading"],
    "healthcare": ["healthcare", "health care", "medical", "pharma", "hospital", "clinical"],
    "ecommerce": ["ecommerce", "e-commerce", "retail", "marketplace", "online shopping"],
    "technology": ["technology", "software", "saas", "tech", "it services"],
    "manufacturing": ["manufacturing", "industrial", "supply chain", "logistics"],
    "education": ["education", "edtech", "e-learning", "academic", "university"],
    "consulting": ["consulting", "advisory", "professional services"],
    "telecommunications": ["telecom", "telecommunications", "5g", "network operator"],
    "energy": ["energy", "oil and gas", "renewable", "utilities"],
    "media": ["media", "entertainment", "publishing", "advertising", "marketing"],
}

DEGREE_KEYWORDS: dict[str, int] = {
    "phd": 4, "ph.d": 4, "doctorate": 4, "doctoral": 4,
    "master": 3, "masters": 3, "mba": 3, "m.s": 3, "m.sc": 3, "m.tech": 3, "mtech": 3,
    "bachelor": 2, "bachelors": 2, "b.s": 2, "b.sc": 2, "b.tech": 2, "btech": 2,
    "b.e": 2, "b.e.": 2, "undergraduate": 2, "associate": 1, "diploma": 1,
}

SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "skills": re.compile(
        r"^(?:technical\s+)?skills|core\s+competencies|technologies|tools?\s*(?:&|and)\s*technologies",
        re.IGNORECASE,
    ),
    "experience": re.compile(
        r"^(?:work\s+)?experience|professional\s+experience|employment(?:\s+history)?|career\s+history",
        re.IGNORECASE,
    ),
    "education": re.compile(
        r"^education|academic\s+background|qualifications",
        re.IGNORECASE,
    ),
    "projects": re.compile(
        r"^projects?(?:\s+experience)?|personal\s+projects|key\s+projects",
        re.IGNORECASE,
    ),
    "certifications": re.compile(
        r"^certifications?|licenses?|credentials|professional\s+certifications",
        re.IGNORECASE,
    ),
    "responsibilities": re.compile(
        r"^responsibilities|key\s+responsibilities|duties|what\s+you(?:'ll|\s+will)\s+do",
        re.IGNORECASE,
    ),
    # Required / must-have patterns — map to the same 'requirements' key
    "requirements": re.compile(
        r"^(?:minimum\s+)?requirements?|required\s+qualifications?|must[\s-]have|essential|"
        r"mandatory|what\s+you(?:'ll|\s+will)\s+need|you\s+(?:must|should)\s+have|"
        r"basic\s+qualifications?|required\s+skills?",
        re.IGNORECASE,
    ),
    # Preferred / nice-to-have patterns — map to 'preferred' key
    "preferred": re.compile(
        r"^preferred\s+qualifications?|nice[\s-]to[\s-]have|desired|bonus|good[\s-]to[\s-]have|"
        r"additional\s+qualifications?|preferred\s+skills?|advantages?|plus(?:es)?",
        re.IGNORECASE,
    ),
}


def parse_job_description(text: str) -> dict[str, Any]:
    """Parse a job description into structured fields.

    Raises:
        ValueError: If the text is empty or too short to be a real JD.
    """
    # ── Input validation ─────────────────────────────────────────────────────
    if not text or not text.strip():
        raise ValueError(
            "The job description is empty. Please upload a valid JD file."
        )
    if len(text.strip()) < 50:
        raise ValueError(
            f"The job description appears too short ({len(text.strip())} chars). "
            "Please upload a complete job description."
        )

    sections = _split_sections(text)

    required_section = _get_section_text(sections, ["requirements"])
    preferred_section = _get_section_text(sections, ["preferred"])
    skills_section    = _get_section_text(sections, ["skills"])
    resp_section      = _get_section_text(sections, ["responsibilities"])

    has_explicit_required = bool(required_section)
    has_explicit_preferred = bool(preferred_section)

    # ── Required skills — STRICT classification ───────────────────────────────
    # A skill is "required" ONLY when it appears in an explicit Required,
    # Must Have, Essential, or Mandatory section header, or in an inline
    # "Required: skill1, skill2" label on a bullet point.
    #
    # Skills mentioned in the Skills section, Responsibilities, or anywhere
    # in the general JD body text are NEVER auto-promoted to required.
    # This prevents technologies like LangChain, OpenAI, RAG, or GitHub from
    # being flagged as required simply because they appear in the JD narrative.
    if has_explicit_required:
        # Only extract from the explicit required/must-have section
        required_skills = normalize_skills(
            _extract_skills_from_text(required_section, strict=True)
        )
    else:
        # No explicit required section — required_skills starts empty.
        # Inline "Required: X" labels (processed below) are the only other source.
        required_skills = []

    # ── Inline markers: scan bullets for 'Required: X' / 'Preferred: X' ──────
    # These are the ONLY other way a skill can become required.
    # e.g. "Required: Python, SQL" or "Must have: Machine Learning"
    inline_req, inline_pref = _extract_inline_skill_markers(text)
    if inline_req:
        required_skills = normalize_skills(required_skills + inline_req)

    required_skills = normalize_skills(required_skills)
    req_set = set(required_skills)

    # ── Preferred skills ──────────────────────────────────────────────────────
    # Priority order for preferred skills:
    #   1. Explicit preferred / nice-to-have section
    #   2. Dedicated Skills section (secondary — treated as soft signal)
    #   3. Full-text extraction capped at 20 (last resort, no penalty applied)
    #
    # Skills in preferred_skills add bonus points but do NOT trigger the
    # missing-required-skills penalty in the ranking engine.
    if has_explicit_preferred:
        preferred_skills = normalize_skills(
            [s for s in _extract_skills_from_text(preferred_section, strict=True)
             if s not in req_set]
        )
    elif skills_section:
        # A dedicated "Technical Skills" or "Technologies" section is treated
        # as preferred, not required — it lists what the team uses, not a gate.
        preferred_skills = normalize_skills(
            [s for s in _extract_skills_from_text(skills_section, strict=True)
             if s not in req_set]
        )
    else:
        # No structured skills section — extract from full text as a soft signal,
        # capped at 20 to avoid noise from the JD narrative.
        preferred_skills = normalize_skills(
            [s for s in _extract_skills_from_text(text, strict=True)
             if s not in req_set]
        )[:20]

    # Merge any inline-labeled preferred skills
    if inline_pref:
        preferred_skills = normalize_skills(
            preferred_skills + [s for s in inline_pref if s not in req_set]
        )

    responsibilities = _extract_bullets(resp_section) if resp_section else _extract_bullets(text)
    education        = _extract_education(text)
    experience_years = parse_years_of_experience(text)
    industry         = _detect_industry(text)
    soft_skills      = _extract_soft_skills(text)

    parsed: dict[str, Any] = {
        "raw_text":              text,
        "required_skills":       required_skills,
        "preferred_skills":      preferred_skills,
        "has_explicit_required": has_explicit_required,
        "has_explicit_preferred": has_explicit_preferred,
        "experience_years":      experience_years,
        "education":             education,
        "responsibilities":      responsibilities,
        "industry":              industry,
        "soft_skills":           soft_skills,
    }

    role_profile, scoring_weights, role_confidence = classify_job_role(parsed)
    parsed["role_profile"] = role_profile
    parsed["role_profile_confidence"] = role_confidence
    parsed["scoring_weights"] = scoring_weights
    return parsed


def _extract_inline_skill_markers(text: str) -> tuple[list[str], list[str]]:
    """Scan bullet/line content for inline Required/Preferred labels.

    Handles patterns like:
      - "Required: Python, SQL, Machine Learning"
      - "Must have: Docker, Kubernetes"
      - "Nice to have: Spark, Airflow"

    Returns:
        (required_skills, preferred_skills) — both as raw extracted strings.
    """
    required_pattern  = re.compile(
        r"(?:required|must[\s-]have|essential|mandatory)\s*:\s*(.+)",
        re.IGNORECASE,
    )
    preferred_pattern = re.compile(
        r"(?:preferred|nice[\s-]to[\s-]have|good[\s-]to[\s-]have|desired|bonus)\s*:\s*(.+)",
        re.IGNORECASE,
    )

    inline_req:  list[str] = []
    inline_pref: list[str] = []

    for line in text.splitlines():
        req_match = required_pattern.search(line)
        if req_match:
            tokens = re.split(r"[,;|]", req_match.group(1))
            inline_req.extend(
                t.strip().lower() for t in tokens
                if 2 <= len(t.strip()) <= 40
            )

        pref_match = preferred_pattern.search(line)
        if pref_match:
            tokens = re.split(r"[,;|]", pref_match.group(1))
            inline_pref.extend(
                t.strip().lower() for t in tokens
                if 2 <= len(t.strip()) <= 40
            )

    # Filter through SKILLS_LEXICON to avoid garbage tokens
    req_filtered  = [s for s in inline_req  if s in SKILLS_LEXICON]
    pref_filtered = [s for s in inline_pref if s in SKILLS_LEXICON]
    return req_filtered, pref_filtered


def parse_resume(text: str, filename: str = "") -> dict[str, Any]:
    """Parse a resume into structured fields."""
    sections = _split_sections(text)

    skills_text = _get_section_text(sections, ["skills"]) or text
    experience_text = _get_section_text(sections, ["experience"]) or ""
    education_text = _get_section_text(sections, ["education"]) or ""
    projects_text = _get_section_text(sections, ["projects"]) or ""
    certs_text = _get_section_text(sections, ["certifications"]) or ""

    skills = _extract_skills_from_text(skills_text)
    if not skills:
        skills = _extract_skills_from_text(text)

    experience_years = parse_career_years_from_history(experience_text or text)
    education = _extract_education(education_text or text)
    projects = _extract_bullets(projects_text) if projects_text else _extract_bullets(text, max_items=5)
    certifications = _extract_bullets(certs_text) if certs_text else _extract_certifications(text)
    career_history = _extract_bullets(experience_text) if experience_text else []
    candidate_name = _extract_candidate_name(text, filename)

    return {
        "raw_text": text,
        "filename": filename,
        "candidate_name": candidate_name,
        "skills": normalize_skills(skills),
        "experience_years": experience_years,
        "experience_text": experience_text,
        "education": education,
        "education_level": _max_degree_level(education),
        "projects": projects,
        "certifications": certifications,
        "career_history": career_history,
    }


def _split_sections(text: str) -> dict[str, str]:
    """Split document text into named sections based on headers."""
    lines = text.splitlines()
    sections: dict[str, str] = {}
    current_key = "header"
    current_lines: list[str] = []

    def _flush_section(key: str, lines_to_flush: list[str]) -> None:
        chunk = "\n".join(lines_to_flush).strip()
        if not chunk:
            return
        if key in sections and sections[key]:
            sections[key] = f"{sections[key]}\n{chunk}".strip()
        else:
            sections[key] = chunk

    for line in lines:
        stripped = line.strip()
        matched_key = None
        for key, pattern in SECTION_PATTERNS.items():
            if stripped and pattern.match(stripped.rstrip(":")):
                matched_key = key
                break

        if matched_key:
            if current_lines:
                _flush_section(current_key, current_lines)
            current_key = matched_key
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        _flush_section(current_key, current_lines)

    return sections


def _get_section_text(sections: dict[str, str], keys: list[str]) -> str:
    """Return combined text for the first matching section keys."""
    for key in keys:
        if key in sections and sections[key]:
            return sections[key]
    return ""


def _extract_skills_from_text(text: str, strict: bool = False) -> list[str]:
    """Find skills from lexicon and (optionally) comma/bullet-separated lists.

    Args:
        text: The text to search.
        strict: If True, only use the SKILLS_LEXICON (safe for JDs where
                freeform bullet tokens produce garbage like sentence fragments).
    """
    if not text:
        return []

    found: list[str] = []
    text_lower = text.lower()

    for skill in SKILLS_LEXICON:
        pattern = re.escape(skill)
        if re.search(rf"\b{pattern}\b", text_lower):
            found.append(skill)

    if not strict:
        # Also pick up comma-separated tokens in skills-like lines (resume mode)
        for line in text.splitlines():
            if any(sep in line for sep in (",", "|", "•", "·", ";")):
                tokens = re.split(r"[,|•·;]", line)
                for token in tokens:
                    cleaned = token.strip().lower()
                    if 2 <= len(cleaned) <= 40 and cleaned.isascii():
                        if cleaned in SKILLS_LEXICON or _looks_like_skill(cleaned):
                            found.append(cleaned)

    return normalize_skills(found)


def _looks_like_skill(token: str) -> bool:
    """Heuristic: short alphanumeric tokens that aren't common words."""
    common_words = {"and", "or", "the", "with", "using", "including", "etc", "years"}
    return token not in common_words and not token.isdigit()


def _extract_soft_skills(text: str) -> list[str]:
    """Extract soft skills mentioned in text."""
    text_lower = text.lower()
    return normalize_skills(
        [s for s in SOFT_SKILLS if re.search(rf"\b{re.escape(s)}\b", text_lower)]
    )


def _extract_education(text: str) -> list[str]:
    """Extract education entries from text."""
    education_lines: list[str] = []
    for line in text.splitlines():
        line_lower = line.lower()
        if any(kw in line_lower for kw in DEGREE_KEYWORDS):
            cleaned = line.strip()
            if cleaned:
                education_lines.append(cleaned)
    return education_lines[:5]


def _max_degree_level(education_entries: list[str]) -> int:
    """Return highest degree level found (0 if none)."""
    max_level = 0
    combined = " ".join(education_entries).lower()
    for keyword, level in DEGREE_KEYWORDS.items():
        if keyword in combined:
            max_level = max(max_level, level)
    return max_level


def _detect_industry(text: str) -> str:
    """Detect industry from keyword map."""
    text_lower = text.lower()
    for industry, keywords in INDUSTRY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return industry
    return "general"


def _extract_bullets(text: str, max_items: int = 10) -> list[str]:
    """Extract bullet points or numbered list items."""
    bullets: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^[\-–—•·*]\s+.+", stripped) or re.match(r"^\d+[\.)]\s+.+", stripped):
            bullet = re.sub(r"^[\-–—•·*\d]+[\.)]?\s*", "", stripped).strip()
            if bullet:
                bullets.append(bullet)
        elif stripped and len(bullets) < max_items and len(stripped) > 20:
            # Non-bullet lines in a section can still be content
            if not any(pattern.match(stripped.rstrip(":")) for pattern in SECTION_PATTERNS.values()):
                bullets.append(stripped)
    return bullets[:max_items]


def _extract_certifications(text: str) -> list[str]:
    """Extract certification mentions from full resume text."""
    cert_patterns = [
        r"(?:AWS|Azure|GCP|Google Cloud)\s+[\w\s]+(?:certified|certification|associate|professional)",
        r"(?:PMP|CISSP|CKA|CKAD|CCNA|CCNP|CPA|CFA|Scrum Master|CSM|ITIL)\b[\w\s]*",
        r"certified\s+[\w\s]+",
    ]
    certs: list[str] = []
    for pattern in cert_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            certs.append(match.group(0).strip())
    return certs[:5]


def _extract_candidate_name(text: str, filename: str) -> str:
    """Heuristic name extraction from resume header."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in lines[:5]:
        # Skip lines that look like headers or contact info
        if re.search(r"@|https?://|linkedin|github|phone|tel:|\+?\d{3}", line, re.IGNORECASE):
            continue
        if any(pattern.match(line.rstrip(":")) for pattern in SECTION_PATTERNS.values()):
            continue
        # Name-like: 2-4 capitalized words
        words = line.split()
        if 2 <= len(words) <= 5 and all(w[0].isupper() for w in words if w.isalpha()):
            alpha_ratio = sum(c.isalpha() or c.isspace() for c in line) / max(len(line), 1)
            if alpha_ratio > 0.8:
                return line

    if filename:
        stem = filename.rsplit(".", 1)[0]
        return stem.replace("_", " ").replace("-", " ").title()

    return "Unknown Candidate"
