"""
backend/app/services/prediction_service.py
Business logic for predictions — called by route handlers.
"""
import os
import sys
import asyncio
import logging
from typing import Optional

log = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

# Lazy-loaded ML components
_PIPELINE = None
_SOURCE_SCORER = None


def _get_pipeline():
    global _PIPELINE
    if _PIPELINE is None:
        from ml.source_credibility.full_pipeline import run_full_pipeline
        _PIPELINE = run_full_pipeline
    return _PIPELINE


def _get_source_scorer():
    global _SOURCE_SCORER
    if _SOURCE_SCORER is None:
        from ml.source_credibility.credibility_scorer import SourceCredibilityScorer
        _SOURCE_SCORER = SourceCredibilityScorer()
    return _SOURCE_SCORER


def get_model_status() -> dict:
    """Check which model files exist — for /health endpoint."""
    base = os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "models")
    return {
        "baseline_pipeline": os.path.exists(os.path.join(base, "baseline_pipeline.pkl")),
        "bert_model":        os.path.exists(os.path.join(base, "bert_finetuned", "config.json")),
        "source_database":   os.path.exists(os.path.join(os.path.dirname(__file__), "..", "..", "..", "ml", "source_credibility", "source_database.json")),
    }


async def run_prediction(text: str, url: Optional[str] = None, run_fact_check: bool = True) -> dict:
    """
    Async wrapper around the synchronous ML pipeline.
    Uses asyncio.to_thread to run blocking ML code without blocking the event loop.
    
    WHY ASYNC?
    FastAPI is async by default. If we call blocking ML code directly,
    the server cannot handle other requests during inference.
    asyncio.to_thread runs it in a thread pool — non-blocking.
    """
    from backend.app.core.config import get_settings
    settings = get_settings()

    def _run():
        from ml.source_credibility.full_pipeline import run_full_pipeline
        result = run_full_pipeline(
            text=text,
            url=url,
            run_fact_check=run_fact_check,
            run_bert=True,
            google_api_key=settings.GOOGLE_FACT_CHECK_API_KEY,
        )
        return result

    # Run blocking code in thread pool
    result = await asyncio.to_thread(_run)

    # Convert to API response format
    return _format_prediction_response(result)


async def run_fact_check_only(text: str) -> dict:
    """Run only the fact verification pipeline."""
    def _run():
        from ml.fact_verification.pipeline import get_pipeline
        pipeline = get_pipeline()
        return pipeline.run(text)

    result = await asyncio.to_thread(_run)
    return result.to_dict()


def get_source_score(domain: str) -> dict:
    """Score a domain for credibility."""
    scorer = _get_source_scorer()
    result = scorer.score_url(domain)
    return result.to_dict()


def _format_prediction_response(result) -> dict:
    """Convert FinalPrediction to API response dict."""
    return {
        "final_score":      result.final_score,
        "final_verdict":    result.final_verdict,
        "final_confidence": result.final_confidence,
        "is_fake":          result.is_fake,
        "scores": {
            "ml_score":         result.ml_score,
            "bert_score":       result.bert_score,
            "baseline_score":   result.baseline_score,
            "fact_check_score": result.fact_check_score,
            "source_score":     result.source_score,
        },
        "source": {
            "domain":  result.source_domain,
            "verdict": result.source_verdict,
            "score":   result.source_score,
        },
        "fact_check": {
            "verdict":             result.fact_verdict,
            "claims_checked":      result.claims_checked,
            "claims_supported":    result.claims_supported,
            "claims_contradicted": result.claims_contradicted,
        },
        "claim_results":      result.claim_results if hasattr(result, "claim_results") else [],
        "evidence_urls":      result.evidence_urls,
        "explanation":        result.explanation,
        "processing_time_ms": result.processing_time_ms,
    }
