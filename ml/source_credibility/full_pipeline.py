"""
=============================================================================
PHASE 5 — full_pipeline.py
=============================================================================
PURPOSE:
  The master end-to-end pipeline that orchestrates ALL phases:
    Phase 2: Baseline ML (TF-IDF + LR)
    Phase 3: BERT deep learning
    Phase 4: Fact Verification
    Phase 5: Source Credibility + Final Ensemble

  This is the single function that Phase 7's FastAPI will call:
    result = await run_full_pipeline(text, url)

FLOW:
  Input (text + optional URL)
      │
      ├─► [Baseline Model]  → baseline_score
      ├─► [BERT Model]      → bert_score
      ├─► [Fact Verifier]   → fact_check_score + claim details
      ├─► [Source Scorer]   → source_score (only if URL given)
      │
      ▼
  [Ensemble Scorer]
      → FinalPrediction (one unified result)

PERFORMANCE NOTE:
  The full pipeline with BERT + Fact Check runs in ~2-5 seconds.
  For the FastAPI, we run Fact Verification asynchronously.
=============================================================================
"""

import os
import sys
import time
import json
import logging
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ml.source_credibility.credibility_scorer import SourceCredibilityScorer
from ml.source_credibility.ensemble           import EnsembleScorer, FinalPrediction

log = logging.getLogger(__name__)

# ─── Lazy singletons ─────────────────────────────────────────────────────────
_SOURCE_SCORER:   Optional[SourceCredibilityScorer] = None
_ENSEMBLE_SCORER: Optional[EnsembleScorer]          = None


def _get_source_scorer() -> SourceCredibilityScorer:
    global _SOURCE_SCORER
    if _SOURCE_SCORER is None:
        _SOURCE_SCORER = SourceCredibilityScorer()
    return _SOURCE_SCORER


def _get_ensemble_scorer() -> EnsembleScorer:
    global _ENSEMBLE_SCORER
    if _ENSEMBLE_SCORER is None:
        _ENSEMBLE_SCORER = EnsembleScorer()
    return _ENSEMBLE_SCORER


# =============================================================================
# Main Pipeline Function
# =============================================================================

def run_full_pipeline(
    text:              str,
    url:               Optional[str] = None,
    run_fact_check:    bool = True,
    run_bert:          bool = True,
    google_api_key:    str  = "",
) -> FinalPrediction:
    """
    Run the complete fake news detection pipeline.

    Args:
        text:           Raw news article text or headline
        url:            Optional source URL (enables source credibility scoring)
        run_fact_check: Whether to run the slow fact verification (default: True)
        run_bert:       Whether to run the BERT model (default: True)
        google_api_key: Optional Google Fact Check API key

    Returns:
        FinalPrediction with all scores and the final verdict
    """
    start_time = time.time()
    log.info(f"Full pipeline started | text_len={len(text):,} | url={'yes' if url else 'no'}")

    results = {
        "bert_score":       None,
        "baseline_score":   None,
        "fact_check_score": None,
        "fact_check_result": None,
        "source_score":     None,
        "source_result":    None,
    }

    # ── Signal 1a: Baseline ML (TF-IDF + LR) ──────────────────────────────────
    try:
        from ml.baseline.predict import predict_text
        bl = predict_text(text)
        results["baseline_score"] = bl.get("prob_real", 0.5)
        log.info(f"Baseline: {bl.get('label')} ({bl.get('confidence'):.3f})")
    except Exception as e:
        log.warning(f"Baseline model unavailable: {e}")

    # ── Signal 1b: BERT ────────────────────────────────────────────────────────
    if run_bert:
        try:
            from ml.deep_learning.predict import predict_bert
            bt = predict_bert(text)
            results["bert_score"] = bt.get("prob_real", 0.5)
            log.info(f"BERT:     {bt.get('label')} ({bt.get('confidence'):.3f})")
        except Exception as e:
            log.warning(f"BERT model unavailable: {e}")

    # ── Signal 2: Fact Verification ───────────────────────────────────────────
    if run_fact_check:
        try:
            from ml.fact_verification.pipeline import get_pipeline as get_fv_pipeline
            fv_pipeline = get_fv_pipeline(google_api_key=google_api_key)
            fv_result   = fv_pipeline.run(text)
            results["fact_check_score"]  = fv_result.fact_trust_score
            results["fact_check_result"] = fv_result
            log.info(f"Fact Check: {fv_result.verdict_summary} (score={fv_result.fact_trust_score:.3f})")
        except Exception as e:
            log.warning(f"Fact verification unavailable: {e}")

    # ── Signal 3: Source Credibility ──────────────────────────────────────────
    if url:
        try:
            src_scorer = _get_source_scorer()
            src_result = src_scorer.score_url(url)
            results["source_score"]  = src_result.score
            results["source_result"] = src_result
            log.info(f"Source:   {src_result.domain} → {src_result.verdict} ({src_result.score:.3f})")
        except Exception as e:
            log.warning(f"Source scoring failed: {e}")

    # ── Final Ensemble ────────────────────────────────────────────────────────
    ensemble_scorer = _get_ensemble_scorer()
    final = ensemble_scorer.combine(
        bert_score        = results["bert_score"],
        baseline_score    = results["baseline_score"],
        fact_check_score  = results["fact_check_score"],
        source_score      = results["source_score"],
        fact_check_result = results["fact_check_result"],
        source_result     = results["source_result"],
    )

    final.processing_time_ms = round((time.time() - start_time) * 1000, 1)

    log.info(f"─── FINAL: {final.final_verdict} | score={final.final_score:.3f} | "
             f"confidence={final.final_confidence*100:.0f}% | {final.processing_time_ms:.0f}ms ───")

    return final


# =============================================================================
# Demo
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    test_cases = [
        {
            "text": (
                "Apple Inc. reported record revenue of $119.6 billion in Q1 2022, "
                "a 11 percent increase year-over-year. CEO Tim Cook credited strong "
                "iPhone 13 demand and growing services revenue."
            ),
            "url":  "https://www.reuters.com/technology/apple-earnings-2022",
        },
        {
            "text": (
                "BOMBSHELL: Scientists reveal that drinking bleach cures COVID-19! "
                "The FDA and CDC are hiding this treatment because Big Pharma makes "
                "billions from vaccines. Share before they DELETE this!!!"
            ),
            "url":  "https://beforeitsnews.com/health/2022/secret-cure",
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n{'═'*65}")
        print(f"TEST CASE {i}")
        print(f"Text: {case['text'][:100]}...")
        print(f"URL:  {case.get('url', 'None')}")
        print(f"{'─'*65}")

        result = run_full_pipeline(
            text=case["text"],
            url=case.get("url"),
            run_fact_check=True,
            run_bert=False,  # Set True if BERT model is trained
        )

        print(f"\n  VERDICT     : {result.final_verdict}")
        print(f"  SCORE       : {result.final_score:.3f}")
        print(f"  IS FAKE?    : {result.is_fake}")
        print(f"  ML          : {result.ml_score:.3f}")
        print(f"  Fact Check  : {result.fact_check_score:.3f}")
        print(f"  Source      : {result.source_score:.3f}")
        print(f"\n{result.explanation}")
        print(f"\n  TIME: {result.processing_time_ms:.0f}ms")
