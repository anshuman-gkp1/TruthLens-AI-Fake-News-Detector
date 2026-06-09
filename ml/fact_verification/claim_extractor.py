"""
=============================================================================
PHASE 4 — claim_extractor.py
=============================================================================
PURPOSE:
  Extract verifiable factual claims from a news article.

  Not every sentence in an article is a "claim" worth verifying.
  We want sentences that:
    • Mention specific named entities (people, organizations, places)
    • Assert something factual (not opinions or hypotheticals)
    • Are self-contained enough to search for

APPROACH:
  1. Sentence tokenization   — split article into sentences
  2. NER (Named Entity Rec.) — find entities in each sentence
  3. Claim scoring           — rank sentences by verifiability
  4. Claim selection         — return the top N most verifiable claims

EXAMPLE:
  Input: "President Biden signed the Inflation Reduction Act in August 2022.
          Critics say the bill is bad. Many people are worried."

  Claim 1: "President Biden signed the Inflation Reduction Act in August 2022."
  Claim 2: (skipped — "Critics say the bill is bad" is an opinion)
  Claim 3: (skipped — "Many people are worried" is vague)

NAMED ENTITY RECOGNITION (NER):
  spaCy's NER model reads a sentence and tags each word with its entity type:
  "Apple [ORG] released iOS 17 [PRODUCT] in September [DATE] 2023 [DATE]"
  "Joe Biden [PERSON] visited Ukraine [GPE] last month [DATE]"

  We score sentences higher if they contain more specific entities
  (PERSON + DATE + ORG = very verifiable claim)
=============================================================================
"""

import re
import logging
from dataclasses import dataclass, field
from typing import List, Optional

log = logging.getLogger(__name__)

# ─── Try importing spaCy — give clear error if missing ───────────────────────
try:
    import spacy
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False
    log.warning("spaCy not installed. Run: pip install spacy && python -m spacy download en_core_web_sm")


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ExtractedClaim:
    """
    A single extracted factual claim from an article.

    Attributes:
        text:           The sentence text (the claim itself)
        entities:       List of (entity_text, entity_label) tuples
        entity_types:   Set of entity type labels found (PERSON, ORG, etc.)
        verifiability:  Score 0.0-1.0 indicating how checkable this claim is
        position:       Sentence position in the article (0-indexed)
        search_query:   Auto-generated search query for evidence retrieval
    """
    text:           str
    entities:       List[tuple] = field(default_factory=list)
    entity_types:   set         = field(default_factory=set)
    verifiability:  float       = 0.0
    position:       int         = 0
    search_query:   str         = ""

    def __repr__(self):
        return f"Claim(verif={self.verifiability:.2f}, text='{self.text[:60]}...')"


# =============================================================================
# ClaimExtractor
# =============================================================================

class ClaimExtractor:
    """
    Extracts verifiable factual claims from news article text using spaCy NER.

    Usage:
        extractor = ClaimExtractor()
        claims = extractor.extract("President Biden signed the bill...")
        for claim in claims:
            print(claim.text, claim.verifiability)
    """

    # Entity type weights — how much does finding this entity type
    # increase the claim's verifiability score?
    ENTITY_WEIGHTS = {
        "PERSON":  0.30,    # Named person = specific and checkable
        "ORG":     0.25,    # Organization = checkable
        "GPE":     0.20,    # Country/city = checkable
        "DATE":    0.20,    # Specific date = very checkable
        "MONEY":   0.25,    # Financial figure = checkable
        "PERCENT": 0.20,    # Statistic = checkable
        "EVENT":   0.20,    # Named event = checkable
        "LAW":     0.25,    # Law/bill = highly checkable
        "PRODUCT": 0.15,    # Product name = somewhat checkable
        "NORP":    0.15,    # Nationality/religion/political group
    }

    # Phrases that indicate opinions/hypotheticals — lower their verifiability
    OPINION_MARKERS = {
        "i think", "i believe", "in my opinion", "many people say",
        "some experts", "reportedly", "allegedly", "critics say",
        "it is believed", "according to some", "may", "might",
        "could be", "possibly", "perhaps", "rumored"
    }

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = None
        self._load_spacy(model_name)

    def _load_spacy(self, model_name: str):
        """Load the spaCy NLP model."""
        if not _SPACY_AVAILABLE:
            log.error("spaCy not available. Install with: pip install spacy")
            log.error("Then: python -m spacy download en_core_web_sm")
            return

        try:
            self.nlp = spacy.load(model_name)
            log.info(f"spaCy model loaded: {model_name}")
        except OSError:
            log.error(f"spaCy model '{model_name}' not found.")
            log.error(f"Run: python -m spacy download {model_name}")
            self.nlp = None

    def _compute_verifiability(self, sentence_text: str, entities: list) -> float:
        """
        Score how verifiable a sentence is (0.0 = not verifiable, 1.0 = highly verifiable).

        Algorithm:
          1. Start with base score 0.1 (all sentences have some verifiability)
          2. Add entity type weights for each unique entity type found
          3. Penalize for opinion markers
          4. Penalize for very short or very long sentences
          5. Cap at 1.0

        Args:
            sentence_text: The sentence string
            entities: List of (entity_text, entity_label) tuples from spaCy

        Returns:
            float between 0.0 and 1.0
        """
        score = 0.10  # Base score

        # Add score for entity types (but only count each TYPE once, not each entity)
        seen_types = set()
        for _, label in entities:
            if label not in seen_types and label in self.ENTITY_WEIGHTS:
                score += self.ENTITY_WEIGHTS[label]
                seen_types.add(label)

        # Penalize opinion markers
        text_lower = sentence_text.lower()
        for marker in self.OPINION_MARKERS:
            if marker in text_lower:
                score -= 0.15
                break   # One penalty is enough

        # Penalize very short sentences (likely headlines, not full claims)
        if len(sentence_text) < 40:
            score -= 0.2

        # Penalize questions (not claims)
        if sentence_text.strip().endswith("?"):
            score -= 0.3

        # Penalize sentences starting with "I" (likely opinion)
        if sentence_text.strip().lower().startswith("i "):
            score -= 0.2

        return max(0.0, min(1.0, score))  # Clamp to [0, 1]

    def _build_search_query(self, sentence_text: str, entities: list) -> str:
        """
        Build an optimized search query from a claim sentence.

        Strategy:
          - Named entities are the most important search terms
          - Remove filler words to get a clean search query
          - Limit to 8-10 words for best search results

        Example:
          "President Biden signed the Inflation Reduction Act in August 2022."
          → "Biden signed Inflation Reduction Act August 2022"
        """
        # Start with entity texts — they're the most informative
        entity_texts = [text for text, label in entities
                        if label in ("PERSON", "ORG", "GPE", "EVENT", "LAW")]

        # Add the most important non-stopword content words from the sentence
        stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "was", "are", "were",
            "be", "been", "that", "this", "it", "its", "he", "she", "they",
            "said", "according", "will", "would", "could", "has", "have",
        }
        content_words = [
            word for word in sentence_text.split()
            if word.lower() not in stopwords and len(word) > 3
        ]

        # Combine: entities first, then content words
        query_parts = entity_texts + [
            w for w in content_words if w not in " ".join(entity_texts)
        ]

        # Deduplicate while preserving order
        seen = set()
        query_parts_dedup = []
        for w in query_parts:
            key = w.lower()
            if key not in seen:
                seen.add(key)
                query_parts_dedup.append(w)

        # Take the first 8 words for the search query
        query = " ".join(query_parts_dedup[:8])
        return query if query else sentence_text[:60]

    def extract(self, article_text: str, max_claims: int = 5) -> List[ExtractedClaim]:
        """
        Main extraction function — process a full article and return top claims.

        Args:
            article_text: Full text of the news article
            max_claims:   Maximum number of claims to return

        Returns:
            List of ExtractedClaim objects, sorted by verifiability (highest first)
        """
        if self.nlp is None:
            log.warning("spaCy not loaded — using fallback claim extraction.")
            return self._fallback_extract(article_text, max_claims)

        if not article_text or not article_text.strip():
            return []

        # ── Step 1: Run spaCy NLP pipeline ────────────────────────────────────
        # This runs tokenization, POS tagging, dependency parsing, AND NER
        doc = self.nlp(article_text)

        # ── Step 2: Process each sentence ────────────────────────────────────
        claims = []
        for sent_idx, sent in enumerate(doc.sents):
            sent_text = sent.text.strip()

            # Skip very short or very long sentences
            if len(sent_text) < 40 or len(sent_text) > 400:
                continue

            # Get named entities in this sentence
            entities = [
                (ent.text, ent.label_)
                for ent in sent.ents
                if ent.label_ in self.ENTITY_WEIGHTS
            ]

            # Skip sentences with no named entities
            if not entities:
                continue

            # Compute verifiability score
            score = self._compute_verifiability(sent_text, entities)

            # Skip very low-verifiability sentences
            if score < 0.2:
                continue

            # Build search query
            query = self._build_search_query(sent_text, entities)

            claim = ExtractedClaim(
                text=sent_text,
                entities=entities,
                entity_types={label for _, label in entities},
                verifiability=round(score, 3),
                position=sent_idx,
                search_query=query,
            )
            claims.append(claim)

        # ── Step 3: Sort by verifiability and return top N ────────────────────
        claims.sort(key=lambda c: c.verifiability, reverse=True)
        top_claims = claims[:max_claims]

        log.info(f"Extracted {len(top_claims)} claims from {len(article_text):,} char article")
        for i, c in enumerate(top_claims):
            log.debug(f"  Claim {i+1} (verif={c.verifiability:.2f}): {c.text[:80]}")

        return top_claims

    def _fallback_extract(self, text: str, max_claims: int) -> List[ExtractedClaim]:
        """
        Fallback extraction without spaCy — uses simple sentence splitting.
        Less accurate but works without spaCy installed.
        """
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)

        claims = []
        for i, sent in enumerate(sentences):
            sent = sent.strip()
            if 40 < len(sent) < 300:
                claim = ExtractedClaim(
                    text=sent,
                    entities=[],
                    entity_types=set(),
                    verifiability=0.5,  # Unknown without NER
                    position=i,
                    search_query=sent[:60],
                )
                claims.append(claim)

        return claims[:max_claims]


# =============================================================================
# Quick self-test
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    extractor = ClaimExtractor()

    test_articles = [
        """
        President Biden signed the Inflation Reduction Act into law on August 16, 2022.
        The legislation, which passed the Senate 51-50 and the House 220-207,
        includes $369 billion for climate and energy programs.
        Critics say it will cause inflation. Many people are worried about the economy.
        The White House said the bill will help millions of Americans.
        Apple announced record profits of $83 billion in Q4 2022.
        """,
        """
        Scientists at MIT have discovered a cure for cancer using a rare herb
        found in the Amazon rainforest. The government is hiding this information.
        Big pharma companies made $500 billion last year suppressing this treatment.
        Share this before they delete it!
        """,
    ]

    for i, article in enumerate(test_articles, 1):
        print(f"\n{'='*60}")
        print(f"ARTICLE {i}:")
        print(f"{'='*60}")
        claims = extractor.extract(article.strip(), max_claims=3)

        if not claims:
            print("No verifiable claims found.")
        else:
            for j, claim in enumerate(claims, 1):
                print(f"\nClaim {j}:")
                print(f"  Text        : {claim.text}")
                print(f"  Entities    : {claim.entities}")
                print(f"  Entity Types: {claim.entity_types}")
                print(f"  Verifiability: {claim.verifiability:.3f}")
                print(f"  Search Query : {claim.search_query}")
