"""
=============================================================================
PHASE 4 — config.py  (Fact Verification Configuration)
=============================================================================
WHY A FACT VERIFICATION ENGINE?
─────────────────────────────────────────────────────────────────────────
Both our models (TF-IDF and BERT) are purely statistical.
They detect PATTERNS associated with fake news (writing style, word choice).

But a well-written fake article can fool style-based models completely.
Example: A fabricated quote from a real senator, written in perfect AP style.
  • TF-IDF model → REAL (style is professional)
  • BERT model   → REAL (language is factual-sounding)
  • Fact checker → FAKE (senator never said that)

The Fact Verification Engine adds a third, independent signal:
  "Do the specific CLAIMS in this article match what trusted sources say?"

ARCHITECTURE:
  Article Text
      │
      ▼
  ① Claim Extraction    (spaCy NER + sentence selection)
      "Claim: Senator X voted against bill Y in 2023"
      │
      ▼
  ② Evidence Retrieval  (Wikipedia API + Google Fact Check API)
      "Wikipedia: Bill Y was passed 54-46 in 2023. X voted FOR."
      │
      ▼
  ③ Claim-Evidence Comparison  (semantic similarity)
      Similarity score: 0.12  (low = claim contradicts evidence)
      │
      ▼
  ④ Trust Score         (0.0 = likely fabricated, 1.0 = well-supported)
      trust_score: 0.18 → LIKELY FAKE

=============================================================================
"""

import os

_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_ML_DIR      = os.path.dirname(_THIS_DIR)
PROJECT_ROOT = os.path.dirname(_ML_DIR)

# ─── Claim Extraction settings ───────────────────────────────────────────────
CLAIM_CONFIG = {
    # spaCy model to use for Named Entity Recognition
    # "en_core_web_sm" = small (12MB)   — faster, slightly less accurate
    # "en_core_web_md" = medium (43MB)  — better accuracy
    # "en_core_web_lg" = large  (742MB) — best accuracy
    "spacy_model": "en_core_web_sm",

    # Entity types to extract for claim building
    # PERSON   → politicians, scientists, celebrities
    # ORG      → companies, governments, institutions
    # GPE      → countries, cities, states
    # DATE     → specific dates and time periods
    # MONEY    → financial figures
    # PERCENT  → statistics and percentages
    # EVENT    → named events (elections, disasters)
    "entity_types": ["PERSON", "ORG", "GPE", "DATE", "MONEY", "PERCENT", "EVENT"],

    # Max claims to extract per article (to limit API calls)
    "max_claims": 5,

    # Min sentence length (chars) to consider as a claim
    "min_sentence_length": 40,

    # Max sentence length (chars) — very long sentences are paragraphs, not claims
    "max_sentence_length": 300,
}

# ─── Evidence Retrieval settings ─────────────────────────────────────────────
RETRIEVAL_CONFIG = {
    # Wikipedia API settings
    "wikipedia": {
        "enabled": True,
        "language": "en",
        "max_results": 3,         # Number of Wikipedia articles to fetch per claim
        "summary_sentences": 5,   # How many sentences of the Wikipedia summary to use
        "timeout_sec": 5,         # HTTP request timeout
    },

    # Google Fact Check API
    # Get your free API key at:
    # https://console.cloud.google.com/apis/library/factchecktools.googleapis.com
    "google_fact_check": {
        "enabled": True,          # Set False if you don't have an API key
        "api_key": os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),  # From env variable
        "max_results": 3,
        "timeout_sec": 5,
        "base_url": "https://factchecktools.googleapis.com/v1alpha1/claims:search",
    },

    # DuckDuckGo fallback (no API key needed, rate-limited)
    "duckduckgo": {
        "enabled": True,          # Fallback when no Fact Check API key
        "max_results": 3,
        "timeout_sec": 8,
    },
}

# ─── Semantic similarity settings ────────────────────────────────────────────
SIMILARITY_CONFIG = {
    # Method for comparing claim vs evidence
    # "tfidf"    = fast, no extra models needed (good default)
    # "sentence_transformers" = much better, needs sentence-transformers package
    "method": "tfidf",

    # Thresholds for scoring:
    # score >= HIGH_THRESHOLD  → claim is SUPPORTED by evidence
    # score >= MED_THRESHOLD   → claim is PARTIALLY supported
    # score <  MED_THRESHOLD   → claim is NOT supported / contradicted
    "high_threshold": 0.65,
    "med_threshold":  0.35,
}

# ─── Trust Score weights ─────────────────────────────────────────────────────
TRUST_SCORE_CONFIG = {
    # When combining evidence from multiple sources, how much to weight each:
    "wikipedia_weight":    0.50,    # Wikipedia is most reliable for factual claims
    "fact_check_weight":   0.35,    # Professional fact-checkers are authoritative
    "duckduckgo_weight":   0.15,    # General web results — less reliable

    # If NO evidence is found for a claim, it's assigned this default score
    # (neither supporting nor contradicting)
    "no_evidence_score": 0.5,

    # Penalty for finding claims that CONTRADICT evidence
    "contradiction_penalty": 0.3,
}

# ─── Cache settings ──────────────────────────────────────────────────────────
CACHE_CONFIG = {
    # Cache Wikipedia/API responses to avoid hitting rate limits
    "enabled": True,
    "cache_dir": os.path.join(PROJECT_ROOT, "ml", "fact_verification", ".cache"),
    "ttl_hours": 24,   # Cache entries expire after 24 hours
}

# ─── Paths ───────────────────────────────────────────────────────────────────
PATHS = {
    "models_dir": os.path.join(PROJECT_ROOT, "ml", "models"),
    "cache_dir":  os.path.join(PROJECT_ROOT, "ml", "fact_verification", ".cache"),
}

LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s | %(levelname)-8s | %(message)s",
    "date_format": "%Y-%m-%d %H:%M:%S",
}
