"""
=============================================================================
PHASE 5 — config.py  (Source Credibility Configuration)
=============================================================================
PURPOSE:
  Configuration for the source credibility scoring system and the final
  ensemble that merges all three signals into one trust score.

FINAL SCORING ARCHITECTURE:
─────────────────────────────────────────────────────────────────────────

  Signal 1: ML Model Score      (Phase 2 + 3)
    • TF-IDF + Logistic Regression: P(REAL)
    • BERT fine-tuned:             P(REAL)
    • Ensemble of both:            weighted average

  Signal 2: Fact Verification Score  (Phase 4)
    • fact_trust_score: 0.0 → 1.0

  Signal 3: Source Credibility Score  (Phase 5)
    • Based on news domain/URL reputation
    • source_credibility_score: 0.0 → 1.0

  FINAL TRUST SCORE = w1 × ML + w2 × FactCheck + w3 × Source
                    = 0.50 × ML + 0.30 × FactCheck + 0.20 × Source

WHY THESE WEIGHTS?
  • ML score (0.50): Most directly trained on real vs fake content
  • Fact check (0.30): Strong signal but slow (API calls) and sparse
  • Source score (0.20): Important but not the primary signal
    (a known fake news site can occasionally publish true articles)

=============================================================================
"""

import os

_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_ML_DIR      = os.path.dirname(_THIS_DIR)
PROJECT_ROOT = os.path.dirname(_ML_DIR)

# ─── Ensemble Weights ─────────────────────────────────────────────────────────
ENSEMBLE_WEIGHTS = {
    # These 3 must sum to 1.0
    "ml_score":              0.50,   # TF-IDF + BERT combined score
    "fact_verification":     0.30,   # Fact check trust score
    "source_credibility":    0.20,   # Domain/source reputation
}

# When Fact Verification is unavailable (e.g., no API key, no claims found),
# redistribute its weight:
ENSEMBLE_WEIGHTS_NO_FACT_CHECK = {
    "ml_score":           0.65,
    "source_credibility": 0.35,
}

# When source URL is not provided (plain text input, no URL):
ENSEMBLE_WEIGHTS_NO_URL = {
    "ml_score":          0.65,
    "fact_verification": 0.35,
}

# ─── ML Model Ensemble ────────────────────────────────────────────────────────
ML_ENSEMBLE = {
    # Weight for baseline (TF-IDF + LR) vs BERT model when combining them
    "bert_weight":     0.70,   # BERT is more powerful
    "baseline_weight": 0.30,   # Baseline is faster, complementary signal
}

# ─── Source Credibility Score Thresholds ─────────────────────────────────────
CREDIBILITY_THRESHOLDS = {
    "very_high":   0.85,    # Major news agencies: Reuters, AP, BBC, NYT
    "high":        0.70,    # Established media: CNN, Fox, WaPo
    "medium":      0.50,    # Smaller but legitimate outlets
    "low":         0.30,    # Tabloids, satire sites, unknown domains
    "very_low":    0.10,    # Known fake news / conspiracy sites
    "unknown":     0.45,    # Domain not in our database → slight suspicion
}

# ─── URL Suspicion Patterns ───────────────────────────────────────────────────
# These patterns in a URL are red flags for fake news
SUSPICIOUS_URL_PATTERNS = [
    "abc.com.co",        # abc.com clone
    "cbsnews.com.co",    # cbs clone
    ".xyz",              # Common fake news TLD
    "worldnewsdailyreport",
    "empirenews",
    "thepeoplesvoice",
    "neonnettle",
    "yournewswire",
    "beforeitsnews",
    "infowars",
    "naturalnews",
    "breitbart",         # Controversial — low credibility
    "theonion",          # Satire (not fake, but not real news)
    "thebabylonbee",     # Satire
    "-news.com.co",      # Clone pattern
    "breaking-news",     # Clickbait pattern
    "truth-news",        # Clickbait pattern
]

# ─── Trusted Domain TLD/pattern indicators ────────────────────────────────────
TRUSTED_INDICATORS = [
    ".gov",              # Government websites
    ".edu",              # Educational institutions
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "washingtonpost.com",
    "theguardian.com",
    "npr.org",
    "pbs.org",
    "who.int",
    "cdc.gov",
    "nih.gov",
    "nature.com",
    "science.org",
]

# ─── Paths ────────────────────────────────────────────────────────────────────
PATHS = {
    "models_dir":   os.path.join(PROJECT_ROOT, "ml", "models"),
    "source_db":    os.path.join(PROJECT_ROOT, "ml", "source_credibility", "source_database.json"),
}

LOG_CONFIG = {
    "level":  "INFO",
    "format": "%(asctime)s | %(levelname)-8s | %(message)s",
}
