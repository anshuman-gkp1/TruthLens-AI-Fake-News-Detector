"""
=============================================================================
PHASE 4 — fact_verifier.py
=============================================================================
PURPOSE:
  Given a claim (text) and a list of evidence pieces, determine whether
  the claim is SUPPORTED, CONTRADICTED, or NOT_FOUND in the evidence.

  This is done using SEMANTIC SIMILARITY — measuring how similar the
  claim's meaning is to the evidence text.

METHODS:
  Method 1: TF-IDF Cosine Similarity (default — no extra models)
  Method 2: Sentence Transformers (better — needs sentence-transformers)

COSINE SIMILARITY:
  Measures the angle between two TF-IDF vectors.
  If two texts have similar words in similar proportions → high similarity.
  Score ranges from 0.0 (completely different) to 1.0 (identical).

  Formula:
    similarity(A, B) = (A · B) / (||A|| × ||B||)
    where A and B are TF-IDF vectors of the claim and evidence.

VERDICT MAPPING:
  similarity ≥ 0.65 → SUPPORTED    (claim matches evidence)
  similarity ≥ 0.35 → PARTIAL      (some overlap but not full support)
  similarity <  0.35 → NOT_FOUND   (no meaningful match)
  (Google FC rating == "False") → CONTRADICTED
=============================================================================
"""

import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)

# ─── TF-IDF similarity (always available) ─────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise         import cosine_similarity

# ─── Optional: Sentence Transformers (better similarity) ─────────────────────
try:
    from sentence_transformers import SentenceTransformer
    _SBERT_AVAILABLE = True
except ImportError:
    _SBERT_AVAILABLE = False


# =============================================================================
# Verdict Enum
# =============================================================================

class Verdict(str, Enum):
    """
    Possible fact-check verdicts for a single claim.
    Using str + Enum so it serializes cleanly to JSON.
    """
    SUPPORTED     = "SUPPORTED"      # Evidence confirms the claim
    PARTIAL       = "PARTIAL"        # Evidence partially supports
    NOT_FOUND     = "NOT_FOUND"      # No relevant evidence found
    CONTRADICTED  = "CONTRADICTED"   # Evidence contradicts the claim


# =============================================================================
# Data Class for Verification Result
# =============================================================================

@dataclass
class ClaimVerification:
    """
    The verification result for a single claim.

    Attributes:
        claim_text:         The original claim sentence
        verdict:            SUPPORTED / PARTIAL / NOT_FOUND / CONTRADICTED
        similarity_score:   Highest cosine similarity found (0.0 - 1.0)
        trust_contribution: How this claim affects the article's trust score
        best_evidence_text: Text of the most similar evidence piece
        best_evidence_url:  Source URL for the best evidence
        best_evidence_src:  Which source (wikipedia, google_fact_check, etc.)
        fact_check_rating:  Direct fact-checker rating if available
        explanation:        Human-readable explanation of the verdict
    """
    claim_text:          str
    verdict:             Verdict   = Verdict.NOT_FOUND
    similarity_score:    float     = 0.0
    trust_contribution:  float     = 0.5
    best_evidence_text:  str       = ""
    best_evidence_url:   str       = ""
    best_evidence_src:   str       = ""
    fact_check_rating:   Optional[str] = None
    explanation:         str       = ""

    def to_dict(self) -> dict:
        return {
            "claim":             self.claim_text[:200],
            "verdict":           self.verdict.value,
            "similarity_score":  round(self.similarity_score, 4),
            "trust_contribution": round(self.trust_contribution, 4),
            "best_evidence_url": self.best_evidence_url,
            "best_evidence_src": self.best_evidence_src,
            "fact_check_rating": self.fact_check_rating,
            "explanation":       self.explanation,
        }


# =============================================================================
# Similarity Engine
# =============================================================================

class SimilarityEngine:
    """
    Computes semantic similarity between a claim and evidence texts.

    Supports two modes:
      "tfidf"    : TF-IDF cosine similarity — fast, always available
      "sbert"    : Sentence-BERT — slower but captures semantic meaning better
    """

    def __init__(self, method: str = "tfidf", sbert_model: str = "all-MiniLM-L6-v2"):
        self.method = method
        self._sbert = None

        if method == "sbert":
            if _SBERT_AVAILABLE:
                log.info(f"Loading Sentence-BERT model: {sbert_model}")
                self._sbert = SentenceTransformer(sbert_model)
                log.info("Sentence-BERT loaded successfully.")
            else:
                log.warning("sentence-transformers not installed. Falling back to TF-IDF.")
                log.warning("Install: pip install sentence-transformers")
                self.method = "tfidf"

    def compute(self, claim: str, evidence_texts: List[str]) -> List[float]:
        """
        Compute similarity scores between a claim and multiple evidence texts.

        Args:
            claim:          The claim sentence
            evidence_texts: List of evidence text strings

        Returns:
            List of similarity scores (same length as evidence_texts)
        """
        if not evidence_texts:
            return []

        if self.method == "sbert" and self._sbert is not None:
            return self._sbert_similarity(claim, evidence_texts)
        else:
            return self._tfidf_similarity(claim, evidence_texts)

    def _tfidf_similarity(self, claim: str, evidence_texts: List[str]) -> List[float]:
        """
        Compute TF-IDF cosine similarity.

        How it works:
          1. Create a corpus = [claim] + all evidence texts
          2. Fit TF-IDF vectorizer on this corpus
          3. Transform all texts to TF-IDF vectors
          4. Compute cosine similarity between claim vector and each evidence vector

        TF-IDF captures WHICH words appear (and their importance)
        but NOT word ORDER or semantic meaning.
        "The president signed the bill" and "The bill was signed by the president"
        would get high similarity (same important words), which is correct here.
        """
        corpus = [claim] + evidence_texts

        try:
            # Use a simple TF-IDF (no stopword removal here — claim texts are already short)
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0)
            tfidf_matrix = vectorizer.fit_transform(corpus)

            # claim is corpus[0], evidence is corpus[1:]
            claim_vec = tfidf_matrix[0]
            evid_vecs = tfidf_matrix[1:]

            # Cosine similarity: dot(claim, evidence) / (||claim|| * ||evidence||)
            similarities = cosine_similarity(claim_vec, evid_vecs)[0]
            return similarities.tolist()

        except Exception as e:
            log.warning(f"TF-IDF similarity error: {e}")
            return [0.0] * len(evidence_texts)

    def _sbert_similarity(self, claim: str, evidence_texts: List[str]) -> List[float]:
        """
        Compute Sentence-BERT similarity.

        How it works:
          1. Encode claim and all evidence texts to 384-dim embedding vectors
             using a pre-trained Sentence-BERT model
          2. Compute cosine similarity between claim embedding and each evidence embedding

        SBERT captures SEMANTIC meaning — "The president approved the legislation"
        and "Biden signed the bill into law" would get HIGH similarity
        even though they share almost no words.
        This is MUCH better than TF-IDF for fact verification.
        """
        all_texts     = [claim] + evidence_texts
        embeddings    = self._sbert.encode(all_texts, convert_to_tensor=True)

        claim_emb  = embeddings[0].unsqueeze(0)
        evid_embs  = embeddings[1:]

        # Cosine similarity in embedding space
        from sentence_transformers.util import cos_sim
        scores = cos_sim(claim_emb, evid_embs)[0]
        return scores.cpu().numpy().tolist()


# =============================================================================
# FactVerifier — Main class
# =============================================================================

class FactVerifier:
    """
    Verify individual claims against retrieved evidence.

    Usage:
        verifier = FactVerifier()
        result = verifier.verify(claim, evidence_list)
        print(result.verdict, result.similarity_score)
    """

    # Verdict thresholds
    HIGH_THRESHOLD = 0.65   # similarity ≥ 0.65 → SUPPORTED
    MED_THRESHOLD  = 0.35   # similarity ≥ 0.35 → PARTIAL

    # Source credibility weights (used to weight similarity scores)
    SOURCE_WEIGHTS = {
        "google_fact_check": 1.0,   # Most authoritative
        "wikipedia":         0.85,
        "duckduckgo":        0.60,
    }

    def __init__(self, similarity_method: str = "tfidf"):
        self.similarity_engine = SimilarityEngine(method=similarity_method)
        log.info(f"FactVerifier initialized (similarity: {similarity_method})")

    def verify(self, claim, evidence_list) -> ClaimVerification:
        """
        Verify a single ExtractedClaim against a list of Evidence objects.

        Algorithm:
          1. Check if any evidence has a direct fact-check rating → immediate verdict
          2. Compute similarity between claim text and each evidence text
          3. Weight similarities by source credibility
          4. Map weighted score to verdict
          5. Compute trust contribution for the scoring pipeline

        Args:
            claim:          ExtractedClaim object from claim_extractor.py
            evidence_list:  List of Evidence objects from evidence_retriever.py

        Returns:
            ClaimVerification object with verdict, scores, and explanation
        """
        claim_text = claim.text if hasattr(claim, "text") else str(claim)

        # ── Case 1: No evidence found ─────────────────────────────────────────
        if not evidence_list:
            return ClaimVerification(
                claim_text=claim_text,
                verdict=Verdict.NOT_FOUND,
                similarity_score=0.0,
                trust_contribution=0.5,  # Neutral — can't confirm or deny
                explanation="No relevant evidence found for this claim.",
            )

        # ── Case 2: Direct fact-check rating (Google FC) ──────────────────────
        # Professional fact-checkers are most authoritative — use their rating directly
        for evidence in evidence_list:
            if evidence.source == "google_fact_check" and evidence.rating:
                rating_lower = evidence.rating.lower()

                # False / Pants on Fire / Mostly False → CONTRADICTED
                if any(kw in rating_lower for kw in ["false", "pants on fire", "incorrect", "misleading"]):
                    return ClaimVerification(
                        claim_text=claim_text,
                        verdict=Verdict.CONTRADICTED,
                        similarity_score=0.0,
                        trust_contribution=0.0,   # Strong evidence of fakery
                        best_evidence_text=evidence.text[:300],
                        best_evidence_url=evidence.url,
                        best_evidence_src="google_fact_check",
                        fact_check_rating=evidence.rating,
                        explanation=(
                            f"Professional fact-checker ({evidence.title}) rated this claim as "
                            f"'{evidence.rating}'. This is a strong indicator of misinformation."
                        ),
                    )

                # True / Mostly True / Correct → SUPPORTED
                if any(kw in rating_lower for kw in ["true", "correct", "accurate"]):
                    return ClaimVerification(
                        claim_text=claim_text,
                        verdict=Verdict.SUPPORTED,
                        similarity_score=1.0,
                        trust_contribution=1.0,
                        best_evidence_text=evidence.text[:300],
                        best_evidence_url=evidence.url,
                        best_evidence_src="google_fact_check",
                        fact_check_rating=evidence.rating,
                        explanation=(
                            f"Professional fact-checker ({evidence.title}) rated this claim as "
                            f"'{evidence.rating}'. The claim appears to be accurate."
                        ),
                    )

        # ── Case 3: Semantic similarity comparison ────────────────────────────
        # Extract text from each evidence piece
        evidence_texts = [e.text for e in evidence_list]

        # Compute similarity scores
        raw_scores = self.similarity_engine.compute(claim_text, evidence_texts)

        # Weight scores by source credibility
        weighted_scores = []
        for i, (score, evidence) in enumerate(zip(raw_scores, evidence_list)):
            weight = self.SOURCE_WEIGHTS.get(evidence.source, 0.5)
            weighted_scores.append(score * weight)

        # Find the best matching evidence
        if not weighted_scores:
            best_idx = 0
            best_score = 0.0
        else:
            best_idx   = int(np.argmax(weighted_scores))
            best_score = float(weighted_scores[best_idx])

        best_evidence = evidence_list[best_idx]
        best_raw      = float(raw_scores[best_idx]) if raw_scores else 0.0

        # ── Map score to verdict ──────────────────────────────────────────────
        if best_raw >= self.HIGH_THRESHOLD:
            verdict          = Verdict.SUPPORTED
            trust_contrib    = 0.85
            explanation = (
                f"The claim closely matches content from {best_evidence.source.replace('_', ' ')} "
                f"(similarity: {best_raw:.2f}). The claim appears to be supported by evidence."
            )
        elif best_raw >= self.MED_THRESHOLD:
            verdict          = Verdict.PARTIAL
            trust_contrib    = 0.55
            explanation = (
                f"The claim partially matches evidence from {best_evidence.source.replace('_', ' ')} "
                f"(similarity: {best_raw:.2f}). Some, but not all, aspects of the claim are supported."
            )
        else:
            verdict          = Verdict.NOT_FOUND
            trust_contrib    = 0.35   # Slightly suspicious — unverified claim
            explanation = (
                f"No strong evidence found supporting this claim. "
                f"Best match similarity was only {best_raw:.2f}. "
                f"This does not necessarily mean the claim is false — it may just be unverified."
            )

        return ClaimVerification(
            claim_text=claim_text,
            verdict=verdict,
            similarity_score=round(best_raw, 4),
            trust_contribution=round(trust_contrib, 4),
            best_evidence_text=best_evidence.text[:300],
            best_evidence_url=best_evidence.url,
            best_evidence_src=best_evidence.source,
            fact_check_rating=best_evidence.rating,
            explanation=explanation,
        )

    def verify_all(self, claims: list, evidence_map: dict) -> List[ClaimVerification]:
        """
        Verify multiple claims. evidence_map maps claim text → list of Evidence.

        Args:
            claims:       List of ExtractedClaim objects
            evidence_map: Dict mapping claim.search_query → List[Evidence]

        Returns:
            List of ClaimVerification objects, one per claim
        """
        results = []
        for claim in claims:
            query    = claim.search_query if hasattr(claim, "search_query") else claim.text[:60]
            evidence = evidence_map.get(query, [])
            result   = self.verify(claim, evidence)
            results.append(result)
            log.info(f"  Verdict: {result.verdict.value:<15} | Sim: {result.similarity_score:.3f} | {claim.text[:60]}")
        return results
