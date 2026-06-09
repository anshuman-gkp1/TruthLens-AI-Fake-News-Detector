"""
=============================================================================
PHASE 4 — pipeline.py
=============================================================================
PURPOSE:
  The main orchestrator that ties together all Phase 4 components:
    ClaimExtractor → EvidenceRetriever → FactVerifier → Trust Score

  This is the function that Phase 7's FastAPI endpoint will call:
    POST /verify  →  pipeline.run(article_text)  →  JSON response

OUTPUT:
  A FactVerificationResult containing:
    - fact_trust_score    : 0.0 (all claims debunked) to 1.0 (all verified)
    - verdict_summary     : "SUPPORTED" | "MIXED" | "UNVERIFIED" | "CONTRADICTED"
    - claims_analyzed     : How many claims were extracted
    - claims_supported    : How many were found SUPPORTED
    - claims_contradicted : How many were found CONTRADICTED
    - claim_results       : Detailed verdict per claim
    - evidence_urls       : All sources referenced
    - processing_time_ms  : How long fact checking took

ARCHITECTURE REVIEW:
  ┌─────────────────────────────────────────────────────────────┐
  │  INPUT: Raw article text                                    │
  │       │                                                     │
  │       ▼                                                     │
  │  [ClaimExtractor]  →  ["Biden signed X", "GDP grew 3%"...] │
  │       │                                                     │
  │       ▼ (for each claim)                                    │
  │  [EvidenceRetriever] → Wikipedia + FactCheck + DDG results  │
  │       │                                                     │
  │       ▼                                                     │
  │  [FactVerifier]     → SUPPORTED / CONTRADICTED / NOT_FOUND  │
  │       │                                                     │
  │       ▼                                                     │
  │  [Trust Scorer]     → fact_trust_score = 0.72               │
  │       │                                                     │
  │       ▼                                                     │
  │  OUTPUT: FactVerificationResult (JSON-serializable)         │
  └─────────────────────────────────────────────────────────────┘
=============================================================================
"""

import os
import sys
import time
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.fact_verification.config            import CLAIM_CONFIG, RETRIEVAL_CONFIG, TRUST_SCORE_CONFIG, PATHS
from ml.fact_verification.claim_extractor   import ClaimExtractor, ExtractedClaim
from ml.fact_verification.evidence_retriever import EvidenceRetriever, Evidence
from ml.fact_verification.fact_verifier     import FactVerifier, ClaimVerification, Verdict

log = logging.getLogger(__name__)


# =============================================================================
# Result Data Class
# =============================================================================

@dataclass
class FactVerificationResult:
    """
    The complete result of fact-checking a news article.
    This is what Phase 7's API endpoint returns to the frontend.
    """
    # Overall score (0.0 = likely fake, 1.0 = well-supported)
    fact_trust_score:     float = 0.5

    # Human-readable overall verdict
    verdict_summary:      str   = "UNVERIFIED"

    # Claim statistics
    claims_analyzed:      int   = 0
    claims_supported:     int   = 0
    claims_partial:       int   = 0
    claims_not_found:     int   = 0
    claims_contradicted:  int   = 0

    # Per-claim details
    claim_results:        List[dict] = field(default_factory=list)

    # All source URLs referenced
    evidence_urls:        List[str]  = field(default_factory=list)

    # Performance tracking
    processing_time_ms:   float = 0.0

    # Flag if no claims could be extracted
    no_claims_found:      bool  = False

    # Error message if something went wrong
    error:                Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "fact_trust_score":    round(self.fact_trust_score, 4),
            "verdict_summary":     self.verdict_summary,
            "claims_analyzed":     self.claims_analyzed,
            "claims_supported":    self.claims_supported,
            "claims_partial":      self.claims_partial,
            "claims_not_found":    self.claims_not_found,
            "claims_contradicted": self.claims_contradicted,
            "claim_results":       self.claim_results,
            "evidence_urls":       self.evidence_urls[:10],  # Limit for response size
            "processing_time_ms":  round(self.processing_time_ms, 1),
            "no_claims_found":     self.no_claims_found,
            "error":               self.error,
        }


# =============================================================================
# Trust Score Calculator
# =============================================================================

def compute_fact_trust_score(claim_verifications: List[ClaimVerification]) -> float:
    """
    Compute an overall fact trust score from individual claim verdicts.

    Algorithm:
      1. Start with neutral score 0.5
      2. For each claim:
         - SUPPORTED    → push score toward 1.0
         - PARTIAL      → small push toward 1.0
         - NOT_FOUND    → neutral (no change)
         - CONTRADICTED → push score strongly toward 0.0 (apply penalty)
      3. Weight by claim verifiability (more verifiable claims count more)
      4. Final score = weighted average of trust contributions

    WHY WEIGHTED AVERAGE?
      Not all claims are equally important.
      A claim with 3 named entities and a specific date is more verifiable
      than a vague claim — it should count more in the final score.

    Returns:
        float: 0.0 to 1.0 (higher = more trustworthy)
    """
    if not claim_verifications:
        return 0.5   # No claims = no information → neutral

    # Trust contribution by verdict
    VERDICT_SCORES = {
        Verdict.SUPPORTED:    0.85,
        Verdict.PARTIAL:      0.60,
        Verdict.NOT_FOUND:    0.45,
        Verdict.CONTRADICTED: 0.05,   # Almost 0 — strongly fake indicator
    }

    weighted_sum    = 0.0
    total_weight    = 0.0

    for verif in claim_verifications:
        # Weight by how verifiable the claim was (from ClaimExtractor)
        # (We don't have this in ClaimVerification, so use similarity as proxy)
        weight = max(0.1, verif.similarity_score)

        verdict_score = VERDICT_SCORES.get(verif.verdict, 0.5)

        # Extra penalty for CONTRADICTED claims (they drag the score down hard)
        if verif.verdict == Verdict.CONTRADICTED:
            weight *= 2.0   # Give contradictions double weight

        weighted_sum  += verdict_score * weight
        total_weight  += weight

    if total_weight == 0:
        return 0.5

    raw_score = weighted_sum / total_weight
    return round(min(1.0, max(0.0, raw_score)), 4)


def get_verdict_summary(trust_score: float, claim_results: List[ClaimVerification]) -> str:
    """
    Convert a numeric trust score to a human-readable verdict summary.

    Also considers the presence of any CONTRADICTED claims —
    even one professional fact-check saying "FALSE" should flag the article.
    """
    # Any contradiction is immediately suspicious regardless of overall score
    has_contradiction = any(r.verdict == Verdict.CONTRADICTED for r in claim_results)

    if has_contradiction:
        return "LIKELY_FAKE"
    elif trust_score >= 0.75:
        return "WELL_SUPPORTED"
    elif trust_score >= 0.55:
        return "PARTIALLY_SUPPORTED"
    elif trust_score >= 0.40:
        return "UNVERIFIED"
    else:
        return "SUSPICIOUS"


# =============================================================================
# Main Pipeline
# =============================================================================

class FactVerificationPipeline:
    """
    End-to-end fact verification pipeline.

    Creates and manages all sub-components (extractor, retriever, verifier).
    Designed to be instantiated once and called many times (efficient caching).

    Usage:
        pipeline = FactVerificationPipeline()
        result   = pipeline.run("Biden signed the Inflation Reduction Act...")
        print(result.fact_trust_score)
        print(result.verdict_summary)
        print(json.dumps(result.to_dict(), indent=2))
    """

    def __init__(
        self,
        google_api_key:     str  = "",
        spacy_model:        str  = "en_core_web_sm",
        similarity_method:  str  = "tfidf",
        use_cache:          bool = True,
        max_claims:         int  = 5,
    ):
        log.info("Initializing Fact Verification Pipeline...")

        self.max_claims = max_claims

        # Extractor: spaCy NER to find claims
        self.extractor = ClaimExtractor(model_name=spacy_model)

        # Retriever: Wikipedia + Google FC + DuckDuckGo
        cache_dir = PATHS["cache_dir"]
        self.retriever = EvidenceRetriever(
            google_api_key=google_api_key,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

        # Verifier: Cosine similarity + verdict mapping
        self.verifier = FactVerifier(similarity_method=similarity_method)

        log.info("✅ Fact Verification Pipeline ready.")

    def run(self, article_text: str) -> FactVerificationResult:
        """
        Run the complete fact verification pipeline on an article.

        Args:
            article_text: Raw news article text

        Returns:
            FactVerificationResult with all scores and details
        """
        start_time = time.time()

        result = FactVerificationResult()

        try:
            # ── Step 1: Extract claims ─────────────────────────────────────────
            log.info("Step 1: Extracting claims...")
            claims = self.extractor.extract(article_text, max_claims=self.max_claims)

            if not claims:
                log.warning("No verifiable claims extracted from article.")
                result.no_claims_found = True
                result.fact_trust_score = 0.5   # Neutral — can't verify anything
                result.verdict_summary  = "UNVERIFIED"
                result.processing_time_ms = (time.time() - start_time) * 1000
                return result

            result.claims_analyzed = len(claims)
            log.info(f"  Extracted {len(claims)} claims.")

            # ── Step 2: Retrieve evidence for each claim ──────────────────────
            log.info("Step 2: Retrieving evidence...")
            evidence_map: Dict[str, List[Evidence]] = {}

            for i, claim in enumerate(claims):
                log.info(f"  Retrieving for claim {i+1}/{len(claims)}: {claim.text[:60]}...")
                query = claim.search_query
                evidence = self.retriever.retrieve(query, max_per_source=2)
                evidence_map[query] = evidence

            # ── Step 3: Verify each claim ─────────────────────────────────────
            log.info("Step 3: Verifying claims...")
            verifications = self.verifier.verify_all(claims, evidence_map)

            # ── Step 4: Aggregate statistics ──────────────────────────────────
            for v in verifications:
                if v.verdict == Verdict.SUPPORTED:
                    result.claims_supported += 1
                elif v.verdict == Verdict.PARTIAL:
                    result.claims_partial += 1
                elif v.verdict == Verdict.NOT_FOUND:
                    result.claims_not_found += 1
                elif v.verdict == Verdict.CONTRADICTED:
                    result.claims_contradicted += 1

            # ── Step 5: Compute overall trust score ───────────────────────────
            result.fact_trust_score = compute_fact_trust_score(verifications)
            result.verdict_summary  = get_verdict_summary(result.fact_trust_score, verifications)

            # ── Step 6: Collect evidence URLs ─────────────────────────────────
            all_urls = []
            for query, evidence_list in evidence_map.items():
                for e in evidence_list:
                    if e.url and e.url not in all_urls:
                        all_urls.append(e.url)
            result.evidence_urls = all_urls

            # ── Step 7: Store per-claim details for API response ──────────────
            result.claim_results = [v.to_dict() for v in verifications]

        except Exception as e:
            log.error(f"Fact verification error: {e}", exc_info=True)
            result.error            = str(e)
            result.fact_trust_score = 0.5
            result.verdict_summary  = "VERIFICATION_ERROR"

        finally:
            result.processing_time_ms = round((time.time() - start_time) * 1000, 1)

        log.info(f"\n{'─'*50}")
        log.info(f"FACT VERIFICATION COMPLETE")
        log.info(f"  Trust Score  : {result.fact_trust_score:.3f}")
        log.info(f"  Verdict      : {result.verdict_summary}")
        log.info(f"  Supported    : {result.claims_supported}/{result.claims_analyzed}")
        log.info(f"  Contradicted : {result.claims_contradicted}/{result.claims_analyzed}")
        log.info(f"  Time         : {result.processing_time_ms:.0f}ms")
        log.info(f"{'─'*50}")

        return result


# =============================================================================
# Singleton factory (for use in Phase 7 FastAPI)
# =============================================================================
_PIPELINE_INSTANCE: Optional[FactVerificationPipeline] = None

def get_pipeline(google_api_key: str = "") -> FactVerificationPipeline:
    """
    Return a singleton FactVerificationPipeline.
    Lazy-initialized on first call — so the FastAPI startup doesn't
    block while loading spaCy.
    """
    global _PIPELINE_INSTANCE
    if _PIPELINE_INSTANCE is None:
        _PIPELINE_INSTANCE = FactVerificationPipeline(
            google_api_key=google_api_key or os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),
        )
    return _PIPELINE_INSTANCE


# =============================================================================
# CLI demo
# =============================================================================
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Fact Verification Pipeline Demo")
    parser.add_argument("--text", type=str, help="Article text to verify")
    parser.add_argument("--demo", action="store_true", help="Run demo examples")
    args = parser.parse_args()

    pipeline = FactVerificationPipeline(
        google_api_key=os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),
    )

    DEMO_ARTICLES = [
        (
            "LIKELY REAL",
            """
            Apple Inc. reported record quarterly revenue of $119.6 billion in Q1 2022,
            up 11% year over year. CEO Tim Cook said the results reflect strong demand
            for the iPhone 13 lineup. The company's services division also posted
            record revenue of $19.5 billion. Apple employs over 164,000 people worldwide
            and is headquartered in Cupertino, California.
            """
        ),
        (
            "LIKELY FAKE",
            """
            Breaking: The FDA has secretly confirmed that 5G towers installed by
            major telecom companies emit radiation that causes brain cancer.
            The World Health Organization has been paid billions to hide this from
            the public. Doctors in Germany have found microchips in COVID-19 vaccines.
            Bill Gates funded the entire operation according to leaked documents.
            Share this before it gets deleted!
            """
        ),
    ]

    if args.demo or not args.text:
        for label, article in DEMO_ARTICLES:
            print(f"\n{'═'*60}")
            print(f"ARTICLE ({label}):")
            print(f"{'─'*60}")
            print(article.strip()[:200] + "...")

            result = pipeline.run(article.strip())

            print(f"\nRESULT:")
            print(json.dumps(result.to_dict(), indent=2))
    else:
        result = pipeline.run(args.text)
        print(json.dumps(result.to_dict(), indent=2))
