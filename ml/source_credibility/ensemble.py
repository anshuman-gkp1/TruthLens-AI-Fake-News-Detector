"""
=============================================================================
PHASE 5 — ensemble.py  (Final Score Combiner)
=============================================================================
PURPOSE:
  This is the FINAL LAYER of the entire ML system.
  It takes scores from all three independent signals and produces one
  unified trust score that drives the final FAKE/REAL verdict.

  This is the function called by Phase 7's POST /predict API endpoint.

WEIGHTED ENSEMBLE FORMULA:
─────────────────────────────────────────────────────────────────────────

  Final Trust Score = w₁ × ML_score
                    + w₂ × fact_verification_score
                    + w₃ × source_credibility_score

  Default weights: w₁=0.50, w₂=0.30, w₃=0.20

WHY ENSEMBLE OVER SINGLE MODEL?
  Ensembles consistently outperform individual models because:
  • Each model has different failure modes
  • When one fails, others compensate
  • Errors are often uncorrelated across different signal types

  Example:
    • Well-written fake article → ML: 0.75 REAL (style fooled model)
    • Claims don't match Wikipedia → Fact check: 0.15
    • Source is infowars.com → Source: 0.05
    • Final: 0.50×0.75 + 0.30×0.15 + 0.20×0.05 = 0.43 → SUSPICIOUS ✅

FINAL VERDICT THRESHOLDS:
  ≥ 0.75 → REAL       (high confidence real)
  ≥ 0.55 → LIKELY_REAL
  ≥ 0.45 → UNCERTAIN
  < 0.45 → LIKELY_FAKE
  < 0.25 → FAKE       (high confidence fake)

=============================================================================
"""

import os
import sys
import json
import time
import logging
from dataclasses import dataclass, field
from typing      import Optional, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.source_credibility.config import (
    ENSEMBLE_WEIGHTS,
    ENSEMBLE_WEIGHTS_NO_FACT_CHECK,
    ENSEMBLE_WEIGHTS_NO_URL,
    ML_ENSEMBLE,
)

log = logging.getLogger(__name__)


# =============================================================================
# Final Result Data Class
# =============================================================================

@dataclass
class FinalPrediction:
    """
    The complete, unified prediction output for a news article.
    This is what Phase 7's API returns as JSON.
    All scores are 0.0 (fake) to 1.0 (real).
    """
    # ── Final outputs ──────────────────────────────────────────────────────────
    final_score:          float  = 0.5      # Weighted ensemble score
    final_verdict:        str    = "UNCERTAIN"
    final_confidence:     float  = 0.5      # Confidence in the verdict (not the score)
    is_fake:              bool   = False

    # ── Individual signal scores ───────────────────────────────────────────────
    ml_score:             float  = 0.5      # Combined BERT + Baseline score
    bert_score:           float  = 0.5      # BERT model P(REAL)
    baseline_score:       float  = 0.5      # TF-IDF+LR P(REAL)
    fact_check_score:     float  = 0.5      # Fact verification trust score
    source_score:         float  = 0.5      # Source credibility score

    # ── Contextual info ───────────────────────────────────────────────────────
    source_domain:        str    = ""
    source_verdict:       str    = "UNKNOWN"
    fact_verdict:         str    = "UNVERIFIED"
    claims_checked:       int    = 0
    claims_supported:     int    = 0
    claims_contradicted:  int    = 0

    # ── Weights applied ────────────────────────────────────────────────────────
    weights_used:         Dict   = field(default_factory=dict)

    # ── Evidence links ─────────────────────────────────────────────────────────
    evidence_urls:        list   = field(default_factory=list)

    # ── Performance ───────────────────────────────────────────────────────────
    processing_time_ms:   float  = 0.0

    # ── Explanation for users ─────────────────────────────────────────────────
    explanation:          str    = ""

    def to_dict(self) -> dict:
        return {
            "final_score":         round(self.final_score, 4),
            "final_verdict":       self.final_verdict,
            "final_confidence":    round(self.final_confidence, 4),
            "is_fake":             self.is_fake,
            "scores": {
                "ml_score":         round(self.ml_score, 4),
                "bert_score":       round(self.bert_score, 4),
                "baseline_score":   round(self.baseline_score, 4),
                "fact_check_score": round(self.fact_check_score, 4),
                "source_score":     round(self.source_score, 4),
            },
            "source": {
                "domain":  self.source_domain,
                "verdict": self.source_verdict,
            },
            "fact_check": {
                "verdict":           self.fact_verdict,
                "claims_checked":    self.claims_checked,
                "claims_supported":  self.claims_supported,
                "claims_contradicted": self.claims_contradicted,
            },
            "weights_used":       self.weights_used,
            "evidence_urls":      self.evidence_urls[:5],
            "processing_time_ms": round(self.processing_time_ms, 1),
            "explanation":        self.explanation,
        }


# =============================================================================
# Score Combiner
# =============================================================================

class EnsembleScorer:
    """
    Combines ML score, fact-check score, and source score
    into one final weighted trust score.

    Handles gracefully when any signal is unavailable (no URL, no API key, etc.)
    """

    # Final verdict thresholds
    VERDICT_MAP = [
        (0.75, "REAL",        False),   # score ≥ 0.75 → REAL
        (0.55, "LIKELY_REAL", False),   # score ≥ 0.55 → LIKELY_REAL
        (0.45, "UNCERTAIN",   False),   # score ≥ 0.45 → UNCERTAIN
        (0.25, "LIKELY_FAKE", True),    # score ≥ 0.25 → LIKELY_FAKE
        (0.00, "FAKE",        True),    # score < 0.25 → FAKE
    ]

    def combine(
        self,
        bert_score:       Optional[float] = None,
        baseline_score:   Optional[float] = None,
        fact_check_score: Optional[float] = None,
        source_score:     Optional[float] = None,
        fact_check_result: Optional[Any]  = None,
        source_result:     Optional[Any]  = None,
    ) -> FinalPrediction:
        """
        Combine all signals into a FinalPrediction.

        Args:
            bert_score:       BERT P(REAL) — 0.0 to 1.0, or None
            baseline_score:   TF-IDF LR P(REAL) — 0.0 to 1.0, or None
            fact_check_score: Fact trust score — 0.0 to 1.0, or None
            source_score:     Source credibility — 0.0 to 1.0, or None
            fact_check_result: Full FactVerificationResult object (optional)
            source_result:     Full SourceCredibilityResult object (optional)

        Returns:
            FinalPrediction with all scores and verdict
        """
        start = time.time()
        result = FinalPrediction()

        # ── Step 1: Compute ML ensemble score ──────────────────────────────────
        ml_score = self._compute_ml_score(bert_score, baseline_score)
        result.ml_score       = ml_score
        result.bert_score     = bert_score     if bert_score     is not None else 0.5
        result.baseline_score = baseline_score if baseline_score is not None else 0.5

        # ── Step 2: Normalize inputs ────────────────────────────────────────────
        have_fact_check = fact_check_score is not None
        have_source     = source_score is not None

        fc_score  = fact_check_score if have_fact_check else 0.5
        src_score = source_score     if have_source     else 0.5

        result.fact_check_score = fc_score
        result.source_score     = src_score

        # ── Step 3: Choose appropriate weight set ──────────────────────────────
        if not have_fact_check and not have_source:
            weights = {"ml_score": 1.0, "fact_verification": 0.0, "source_credibility": 0.0}
        elif not have_fact_check:
            weights = ENSEMBLE_WEIGHTS_NO_FACT_CHECK
        elif not have_source:
            weights = ENSEMBLE_WEIGHTS_NO_URL
        else:
            weights = ENSEMBLE_WEIGHTS

        result.weights_used = {k: round(v, 2) for k, v in weights.items()}

        # ── Step 4: Weighted ensemble ───────────────────────────────────────────
        final_score = (
            weights["ml_score"]           * ml_score  +
            weights.get("fact_verification", 0.0) * fc_score   +
            weights.get("source_credibility", 0.0) * src_score
        )
        result.final_score = round(min(1.0, max(0.0, final_score)), 4)

        # ── Step 5: Map score to verdict ───────────────────────────────────────
        for threshold, verdict, is_fake in self.VERDICT_MAP:
            if result.final_score >= threshold:
                result.final_verdict = verdict
                result.is_fake       = is_fake
                break

        # ── Step 6: Compute confidence ─────────────────────────────────────────
        # Confidence = how far from the decision boundary (0.5)
        # Score of 0.9 → confidence 0.80   (clear REAL)
        # Score of 0.5 → confidence 0.00   (total uncertainty)
        # Score of 0.1 → confidence 0.80   (clear FAKE)
        distance_from_center = abs(result.final_score - 0.5) * 2   # 0.0 to 1.0
        result.final_confidence = round(distance_from_center, 4)

        # ── Step 7: Pull extra context from result objects ─────────────────────
        if source_result:
            result.source_domain  = getattr(source_result, "domain", "")
            result.source_verdict = getattr(source_result, "verdict", "UNKNOWN")

        if fact_check_result:
            result.fact_verdict         = getattr(fact_check_result, "verdict_summary", "UNVERIFIED")
            result.claims_checked       = getattr(fact_check_result, "claims_analyzed", 0)
            result.claims_supported     = getattr(fact_check_result, "claims_supported", 0)
            result.claims_contradicted  = getattr(fact_check_result, "claims_contradicted", 0)
            result.evidence_urls        = getattr(fact_check_result, "evidence_urls", [])

        # ── Step 8: Build explanation text ────────────────────────────────────
        result.explanation = self._build_explanation(result, weights, have_fact_check, have_source)

        result.processing_time_ms = round((time.time() - start) * 1000, 1)

        log.info(f"Ensemble result: {result.final_verdict} (score={result.final_score:.3f})")
        log.info(f"  ML={ml_score:.3f} | FactCheck={fc_score:.3f} | Source={src_score:.3f}")

        return result

    def _compute_ml_score(
        self,
        bert_score:     Optional[float],
        baseline_score: Optional[float],
    ) -> float:
        """
        Combine BERT and baseline scores with configured weights.
        Falls back gracefully if only one model is available.
        """
        if bert_score is not None and baseline_score is not None:
            # Weighted average of both models
            w_bert = ML_ENSEMBLE["bert_weight"]
            w_base = ML_ENSEMBLE["baseline_weight"]
            return round(w_bert * bert_score + w_base * baseline_score, 4)
        elif bert_score is not None:
            return round(bert_score, 4)
        elif baseline_score is not None:
            return round(baseline_score, 4)
        else:
            return 0.5   # No ML scores available

    def _build_explanation(
        self,
        result:           "FinalPrediction",
        weights:          dict,
        have_fact_check:  bool,
        have_source:      bool,
    ) -> str:
        """
        Build a human-readable explanation of why the model gave this verdict.
        This is what the UI displays to users.
        """
        lines = []

        # Overall verdict line
        verdict_text = {
            "REAL":        "✅ This article appears to be credible real news.",
            "LIKELY_REAL": "🟡 This article is likely real but contains some unverified claims.",
            "UNCERTAIN":   "⚠️  We cannot confidently determine if this is real or fake.",
            "LIKELY_FAKE": "🟠 This article shows signs of misinformation.",
            "FAKE":        "🔴 This article is likely fake news.",
        }.get(result.final_verdict, "⚠️  Analysis inconclusive.")

        lines.append(verdict_text)
        lines.append(f"\nConfidence: {result.final_confidence*100:.0f}%")
        lines.append(f"\n📊 Score Breakdown:")

        # ML score
        ml_label = "Real" if result.ml_score >= 0.5 else "Fake"
        lines.append(f"  • Text Analysis (AI Model): {result.ml_score:.2f} → leans {ml_label}")

        # Fact check
        if have_fact_check:
            lines.append(f"  • Fact Verification: {result.fact_check_score:.2f} ({result.fact_verdict})")
            if result.claims_contradicted > 0:
                lines.append(f"    ⚠️  {result.claims_contradicted} claim(s) were contradicted by fact-checkers.")
            if result.claims_supported > 0:
                lines.append(f"    ✅ {result.claims_supported} claim(s) were confirmed by reliable sources.")
        else:
            lines.append(f"  • Fact Verification: Not performed (no API key or no verifiable claims)")

        # Source
        if have_source and result.source_domain:
            lines.append(f"  • Source Credibility ({result.source_domain}): {result.source_score:.2f} ({result.source_verdict})")
        else:
            lines.append(f"  • Source Credibility: Not applicable (no URL provided)")

        return "\n".join(lines)


# =============================================================================
# Convenience function for Phase 7
# =============================================================================

_SCORER_SINGLETON: Optional[EnsembleScorer] = None

def get_ensemble_scorer() -> EnsembleScorer:
    """Return singleton EnsembleScorer."""
    global _SCORER_SINGLETON
    if _SCORER_SINGLETON is None:
        _SCORER_SINGLETON = EnsembleScorer()
    return _SCORER_SINGLETON


# =============================================================================
# Demo
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scorer = EnsembleScorer()

    test_cases = [
        {
            "name": "Credible Reuters article",
            "bert_score": 0.92, "baseline_score": 0.89,
            "fact_check_score": 0.85, "source_score": 0.98,
        },
        {
            "name": "Fake news — all signals agree",
            "bert_score": 0.18, "baseline_score": 0.22,
            "fact_check_score": 0.10, "source_score": 0.05,
        },
        {
            "name": "Tricky — well-written fake on suspicious site",
            "bert_score": 0.75, "baseline_score": 0.70,
            "fact_check_score": 0.15, "source_score": 0.08,
        },
        {
            "name": "Unknown source, no URL provided",
            "bert_score": 0.82, "baseline_score": 0.79,
            "fact_check_score": 0.70, "source_score": None,
        },
    ]

    for case in test_cases:
        print(f"\n{'═'*60}")
        print(f"Case: {case['name']}")
        print(f"{'─'*60}")

        result = scorer.combine(
            bert_score=case.get("bert_score"),
            baseline_score=case.get("baseline_score"),
            fact_check_score=case.get("fact_check_score"),
            source_score=case.get("source_score"),
        )

        print(f"  ML Score    : {result.ml_score:.3f}")
        print(f"  Fact Check  : {result.fact_check_score:.3f}")
        print(f"  Source      : {result.source_score:.3f}")
        print(f"  ─────────────────────────────")
        print(f"  Final Score : {result.final_score:.3f}")
        print(f"  Verdict     : {result.final_verdict}")
        print(f"  Is Fake?    : {result.is_fake}")
        print(f"  Confidence  : {result.final_confidence*100:.0f}%")
        print(f"\n{result.explanation}")
