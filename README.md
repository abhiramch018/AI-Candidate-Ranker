# AI Candidate Ranking System

> **Semantic Resume Intelligence Platform** — Upload a Job Description and a candidate dataset; get AI-ranked results with explainable scores, skill gap analysis, role-aware weighting, and export-ready reports in seconds.

---

## Overview

The AI Candidate Ranking System is a modular Python application that ranks candidates against a Job Description (JD). It combines **Sentence Transformers**, **FAISS vector search**, and a **9-component adaptive scoring engine** to produce fair, explainable rankings — not just keyword matching.

The engine automatically detects the role type from the JD (e.g. ML Engineer, Data Analyst, Research Scientist) and adjusts scoring weights so each job is evaluated on what actually matters for that role.

---

## Features

### AI Ranking Engine
- **Adaptive job-aware weighting** — Classifies the JD into a role profile and selects a predefined weight set (falls back to defaults when confidence is low)
- **Multi-section semantic matching** — Embeds Career History (50%), Summary (30%), and Projects (20%) separately for richer similarity signals
- **FAISS-accelerated search** — Cosine similarity via L2-normalized inner-product index; candidates encoded in a single batched call
- **Synonym-aware skill matching** — 70+ AI/ML synonym pairs (e.g. `PyTorch ↔ Torch`, `LLM ↔ Large Language Models`, `FAISS ↔ Vector Search`)
- **Required vs Preferred skill separation** — Parses explicit JD sections (`Must Have`, `Required`, `Nice to Have`, `Preferred`) with graduated penalty for missing required skills
- **Production experience scoring** — Rewards evidence of shipped ML/AI systems in career history and projects; penalises tutorial/demo-only profiles
- **Career relevance scoring** — Rewards ML/AI career titles and production ownership; penalises unrelated roles unless the JD is production-ML focused
- **Learning vs professional detection** — Reduces inflated scores when self-study, side projects, or tutorials dominate over professional evidence
- **Recommendation gating** — Final recommendation depends on score, required-skill coverage, career relevance, and production evidence
- **Score calibration** — Monotonic min-max + logistic spread so mid-tier candidates are differentiated (typical range ~5–95)

### Enterprise Dashboard (Streamlit)
- Dark glassmorphism UI with KPI cards, filters, analytics charts, and candidate detail drawer
- Best Match card with matched/missing required skills
- Native ranking table with semantic, skill, and experience sub-scores
- Export to **CSV**, **Excel**, **JSON**, and **PDF**

---

## Scoring Components

All nine components are always computed. Their **weights change per role profile**.

| Component | Default Weight | Description |
|---|---|---|
| Semantic Similarity | 28% | Multi-section weighted embedding score |
| Skill Match | 25% | Synonym-aware overlap with required/preferred skills |
| Experience Match | 15% | Smooth years-of-experience alignment curve |
| Project Match | 10% | Hands-on achievement relevance |
| Education Match | 5% | Degree level alignment |
| Certification Match | 4% | Certification relevance to JD skills |
| Production Experience | 5% | Evidence of shipped production ML/AI systems |
| Career Relevance | 5% | Alignment of career titles and history with the role |
| Platform Signals | 3% | GitHub activity, profile completeness, open-to-work |

### Adaptive Role Profiles

During JD parsing, the engine classifies the role from title keywords, required skills, and responsibilities. If classification confidence is ≥ 15%, a role-specific weight profile is used.

| Role Profile | Typical Priority |
|---|---|
| **ML Engineer** | Skills 30%, Semantic 25%, Production 15%, Career 10% |
| **Data Analyst** | Skills 35%, Experience 20%, Semantic 20% |
| **Research Scientist** | Education + Projects 20% each, Semantic 25%, Skills 20% |
| **Data Scientist** | Skills 28%, Semantic 22%, Experience 15%, Projects 12% |
| **Backend Engineer** | Skills 30%, Experience 20%, Semantic 20%, Projects 12% |
| **General (Default)** | Used when the role cannot be classified confidently |

Role profiles and weights are defined in `src/role_profiles.py`.

### Recommendation Tiers

| Score | Recommendation |
|---|---|
| 90+ | Strong Hire |
| 80–89 | Technical Interview Recommended |
| 70–79 | Consider |
| 60–69 | Screening Recommended |
| < 60 | Not Recommended |

Recommendations can be downgraded when required-skill coverage is low, career relevance is weak, or production evidence is insufficient for top tiers.

---

## AI Explanation Engine

Every candidate receives a structured, non-contradictory explanation:

```
Overall Match: 87.3%
- Role Profile: ML Engineer (confidence 75%)
- Active Weights: Skills 30%, Semantic 25%, Production 15%, Career 10%, Experience 10%, ...
- Semantic Similarity: 74.4% — Good semantic alignment.
- Career Relevance: 100.0% — Strong ML/AI career alignment.
- Matched Required Skills: Machine Learning, Nlp, Faiss, Transformers
- Missing Required Skills: Python
- Production Experience: 45.0% — Solid evidence of production deployment...
- Experience: 6.0 years (meets 4.0-year requirement).
- Education: M.Tech in Computer Engineering from SRM University
- Recommendation: Strong Hire.
```

When the JD has no explicit Required section, the explanation states that clearly instead of showing misleading `None` values.

---

## Quick Start

### Prerequisites
- Python 3.10+
- Git

### 1. Clone the repository
```bash
git clone https://github.com/your-username/AI-Candidate-Ranker.git
cd AI-Candidate-Ranker
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Project Structure

```
AI-Candidate-Ranker/
│
├── app.py                      # Streamlit dashboard — upload, rank, export
├── requirements.txt            # Python dependencies
├── candidate_schema.json       # Reference schema for candidate JSON structure
├── sample_candidates.json      # Large sample dataset for testing
│
├── src/
│   ├── ranking.py              # Core scoring engine (9-component adaptive scorer)
│   ├── role_profiles.py        # JD role classification + weight profiles
│   ├── production_score.py     # Production ML/AI evidence scorer
│   ├── embeddings.py           # Sentence Transformer + FAISS embedding pipeline
│   ├── parser.py               # JD and resume parser (required/preferred split)
│   ├── dataset_loader.py       # JSON/JSONL loader with robust validation
│   ├── extractor.py            # PDF/DOCX text extraction
│   ├── export.py               # CSV, Excel, JSON, PDF export utilities
│   ├── utils.py                # Shared utilities (normalize, overlap, clamp)
│   └── ui/
│       ├── components.py       # HTML component renderers
│       └── styles.py           # CSS definitions
│
├── models/                     # Cached Sentence Transformer model files
└── data/                       # Optional: place your candidate datasets here
```

---

## Workflow

```
Upload Job Description (.pdf / .docx / .txt)
              ↓
Upload Candidate Dataset (.json / .jsonl)
              ↓
Click "Rank Candidates"
              ↓
AI Engine processes all candidates:
  • Parses JD → required/preferred skills, experience, education, responsibilities
  • Classifies role profile → selects adaptive scoring weights
  • Loads & validates candidate dataset
  • Generates multi-section embeddings (career / summary / projects)
  • Scores all 9 components per candidate
  • Applies learning-dominance penalties and required-skill gaps
  • Calibrates and sorts by final score (0–100), assigns ranks
  • Generates gated recommendation + structured explanation
              ↓
Results Dashboard:
  • KPI cards (best match, highest score, average)
  • Best Match profile card with matched/missing skills
  • Interactive ranking table with sub-scores
  • Candidate detail drawer with full explanation
  • Analytics charts (score distribution, skill frequency)
              ↓
Export:
  • submission.csv (Top 100) — `candidate_id`, `rank`, `score`, `reasoning`
  • rankings.xlsx / rankings.json / rankings.pdf
```

---

## Candidate Dataset Format

Your dataset must be a **JSON array** or **JSONL file** following this structure (see `candidate_schema.json` for the full schema):

```json
[
  {
    "candidate_id": "CAND_001",
    "profile": {
      "anonymized_name": "Aarav Singh",
      "headline": "Senior ML Engineer",
      "summary": "5+ years building NLP and recommendation systems...",
      "years_of_experience": 5.5,
      "current_title": "ML Engineer",
      "current_company": "Flipkart"
    },
    "career_history": [
      {
        "title": "ML Engineer",
        "company": "Flipkart",
        "duration_months": 24,
        "description": "Built real-time recommendation engine using collaborative filtering..."
      }
    ],
    "education": [
      {
        "degree": "B.Tech",
        "field_of_study": "Computer Science",
        "institution": "IIT Bombay",
        "tier": "Tier 1"
      }
    ],
    "skills": [
      { "name": "Python",          "proficiency": "expert",     "duration_months": 60 },
      { "name": "Machine Learning",  "proficiency": "advanced",   "duration_months": 48 },
      { "name": "NLP",             "proficiency": "intermediate","duration_months": 24 }
    ],
    "certifications": [
      { "name": "AWS Machine Learning Specialty", "issuer": "Amazon", "year": 2023 }
    ],
    "redrob_signals": {
      "github_activity_score": 72,
      "profile_completeness_score": 88,
      "open_to_work_flag": true,
      "skill_assessment_scores": { "Python": 91, "Machine Learning": 85 }
    }
  }
]
```

---

## Submission CSV Format

The **submission.csv** download follows the challenge specification:

| Column | Type | Required? | Description |
|---|---|---|---|
| `candidate_id` | string | Yes | Candidate ID from the dataset (`CAND_XXXXXXX`) |
| `rank` | integer | Yes | Rank position 1–100 (unique, non-increasing by score) |
| `score` | float | Yes | Normalised match score in `[0.0, 1.0]`, 6 decimal places |
| `reasoning` | string | Yes | Factual one-line explanation derived from the profile (≤300 chars) |

**Header row (exact order):**
```csv
candidate_id,rank,score,reasoning
```

**Example:**
```csv
candidate_id,rank,score,reasoning
CAND_0000031,1,0.950000,6.0yr Recommendation Systems Engineer at Swiggy; strong match on Machine Learning, Nlp, Faiss, Transformers; Strong Hire
CAND_0000001,2,0.560000,6.9yr Backend Engineer at Mindtree; strong match on Nlp, Faiss; Not Recommended
```

Scores are `final_score / 100`. Ties are broken by `candidate_id` ascending.

---

The engine understands 70+ AI/ML synonym relationships. Examples:

| Skill | Recognized Aliases |
|---|---|
| `LLM` | GPT, Gemini, Claude, Mistral, LLaMA, Large Language Models |
| `NLP` | Natural Language Processing, Speech Recognition, NER, Text Mining |
| `Transformers` | HuggingFace, BERT, T5, RoBERTa, Sentence Transformers |
| `Fine-tuning` | LoRA, QLoRA, RLHF, Instruction Tuning |
| `FAISS` | Vector Search, Pinecone, Weaviate, Qdrant, Vector Database |
| `PyTorch` | Torch, PyTorch Lightning |
| `TensorFlow` | TF, TF2, Keras |
| `Deep Learning` | Neural Networks, ANN, DNN |
| `Computer Vision` | Image Recognition, Object Detection, OCR |
| `RAG` | Retrieval Augmented Generation |

---

## Configuration

### Default Scoring Weights

Default weights (used when role classification is uncertain) are in `src/role_profiles.py`:

```python
DEFAULT_WEIGHTS = {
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
```

### Role Profiles

Add or edit profiles in `src/role_profiles.py` → `WEIGHT_PROFILES` and `_ROLE_SIGNALS`. Each profile must sum to 1.0.

### Embedding Model

The default model is `all-MiniLM-L6-v2` (fast, ~80 MB). Change it in `src/embeddings.py`:

```python
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
# Other options: "all-mpnet-base-v2" (higher quality), "paraphrase-multilingual-MiniLM-L12-v2" (multilingual)
```

Models are cached locally in the `models/` directory after first download.

---

## Error Handling

The system handles common failure modes gracefully:

| Error | Behaviour |
|---|---|
| Empty JD file | Clear error: *"The job description is empty"* |
| JD too short (< 50 chars) | Clear error with character count |
| Empty JSON array `[]` | Error: *"JSON file contains an empty array"* |
| Invalid JSON syntax | Error with exact line/column from parser |
| Malformed JSONL lines | Skipped with warning (up to 3 shown) |
| Duplicate candidate IDs | Deduplicated (last wins), warning issued |
| Missing candidate fields | Safe defaults applied, processing continues |
| Invalid `years_of_experience` | Coerced to `0.0`, no crash |
| Zero valid candidates | Fatal error with first failure reason |

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | ≥ 1.28 | Web UI framework |
| `sentence-transformers` | ≥ 2.2 | Semantic embedding model |
| `faiss-cpu` | ≥ 1.7.4 | Vector similarity search |
| `scikit-learn` | ≥ 1.3 | L2 normalization |
| `pandas` | ≥ 2.0 | Data manipulation |
| `numpy` | ≥ 1.24 | Array operations |
| `pdfplumber` | ≥ 0.10 | PDF text extraction |
| `python-docx` | ≥ 1.0 | DOCX text extraction |
| `plotly` | ≥ 5.18 | Analytics charts |
| `openpyxl` | ≥ 3.1 | Excel export |
| `fpdf2` | ≥ 2.7 | PDF export |

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-improvement`
3. Commit your changes: `git commit -m "Add: my improvement"`
4. Push to the branch: `git push origin feature/my-improvement`
5. Open a Pull Request

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with Python · Streamlit · Sentence Transformers · FAISS
</div>
