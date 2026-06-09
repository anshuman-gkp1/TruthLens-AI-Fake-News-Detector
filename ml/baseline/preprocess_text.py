"""
=============================================================================
PHASE 2 — preprocess_text.py  (NLP Preprocessing Pipeline)
=============================================================================
PURPOSE:
  Transform raw cleaned text into ML-ready tokens.
  This step sits BETWEEN the data/preprocess.py (basic text cleaning)
  and the TF-IDF vectorizer.

PIPELINE:
  cleaned_text
      │
      ▼
  Tokenization          → Split sentence into individual words
      │
      ▼
  Stopword Removal      → Drop words like "the", "is", "and"
      │
      ▼
  Lemmatization         → "running" → "run", "better" → "good"
      │
      ▼
  Token Filtering       → Drop tokens < 2 chars, keep only alphabetic
      │
      ▼
  Rejoin               → " ".join(tokens) → ready for TF-IDF

WHY LEMMATIZATION (not Stemming)?
  Stemming (Porter/Snowball) is faster but crude:
    "running" → "run" ✅    "better" → "better" ❌    "studies" → "studi" ❌
  Lemmatization uses a vocabulary:
    "running" → "run" ✅    "better" → "good" ✅     "studies" → "study" ✅
  For a resume project, lemmatization shows you know the distinction.
=============================================================================
"""

import re
import logging
from functools import lru_cache

# ─── NLTK setup ───────────────────────────────────────────────────────────────
# We download required NLTK data once and cache the result.
# NLTK stores downloads in ~/nltk_data (persists across script runs).
import nltk

def _download_nltk_resources():
    """Download required NLTK corpora if not already present."""
    resources = [
        ("tokenizers/punkt",         "punkt"),
        ("tokenizers/punkt_tab",     "punkt_tab"),
        ("corpora/stopwords",        "stopwords"),
        ("corpora/wordnet",          "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            logging.info(f"Downloading NLTK resource: {name}")
            nltk.download(name, quiet=True)

_download_nltk_resources()

from nltk.corpus   import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem     import WordNetLemmatizer

# ─── Singletons — create once, reuse forever (expensive objects) ──────────────
_LEMMATIZER  = WordNetLemmatizer()
_STOP_WORDS  = set(stopwords.words("english"))

# Add domain-specific stopwords that add no predictive signal
_CUSTOM_STOPS = {
    "said", "would", "also", "one", "two", "three", "new", "year",
    "time", "people", "made", "reuters", "ap", "associated", "press",
    "washington", "new", "york", "could", "may", "like", "get",
}
_STOP_WORDS.update(_CUSTOM_STOPS)

log = logging.getLogger(__name__)


# ─── Main text preprocessing function ────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Apply full NLP preprocessing to a single text string.

    Steps:
      1. Guard against non-string input
      2. Tokenize into words using NLTK's punkt tokenizer
      3. Remove stopwords
      4. Lemmatize remaining tokens
      5. Filter: keep only alphabetic tokens of length >= 2
      6. Rejoin into a single string

    Args:
        text: A cleaned news article string (output of data/preprocess.py)

    Returns:
        A space-joined string of processed tokens.
        Example: "president signed executive order" → "president sign executive order"
    """
    # Step 1: Type guard
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 2: Tokenize
    # word_tokenize uses the Punkt sentence tokenizer internally, which
    # handles contractions ("don't" → ["do", "n't"]) and punctuation correctly.
    tokens = word_tokenize(text.lower())

    # Step 3 & 4 & 5: Filter + lemmatize in a single pass (efficiency)
    processed_tokens = []
    for token in tokens:
        # Keep only alphabetic tokens (removes "123", "n't", "--", etc.)
        if not token.isalpha():
            continue

        # Remove stopwords
        if token in _STOP_WORDS:
            continue

        # Remove very short tokens (single letters like "a", "i" that slipped through)
        if len(token) < 2:
            continue

        # Lemmatize: convert to base form
        # Default POS is noun ("n"). For better accuracy we'd use POS tagging,
        # but noun lemmatization covers most important cases and is faster.
        lemma = _LEMMATIZER.lemmatize(token, pos="n")

        processed_tokens.append(lemma)

    # Step 6: Rejoin
    return " ".join(processed_tokens)


def preprocess_batch(texts, show_progress: bool = True) -> list:
    """
    Apply preprocess_text() to a list/Series of texts.

    Args:
        texts: Iterable of raw text strings (e.g., a pandas Series)
        show_progress: If True, print a progress update every 5000 rows.

    Returns:
        List of preprocessed text strings.
    """
    results = []
    total = len(texts) if hasattr(texts, "__len__") else None

    for i, text in enumerate(texts):
        results.append(preprocess_text(text))

        if show_progress and (i + 1) % 5000 == 0:
            pct = f"{(i+1)/total*100:.1f}%" if total else f"{i+1} rows"
            log.info(f"  Preprocessing progress: {i+1:,} / {total or '?'} ({pct})")

    return results


# ─── Quick self-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    test_cases = [
        "The President signed an executive order yesterday, which would affect millions of Americans.",
        "BREAKING: Scientists discover that vaccines cause autism, government is HIDING the truth!!!",
        "According to Reuters, the Federal Reserve raised interest rates by 0.25%.",
        "Share this before they DELETE it! The elites don't want you to know.",
    ]

    print("─" * 60)
    print("NLP PREPROCESSING DEMO")
    print("─" * 60)
    for text in test_cases:
        result = preprocess_text(text)
        print(f"\nOriginal : {text[:80]}...")
        print(f"Processed: {result[:80]}...")
    print("─" * 60)
