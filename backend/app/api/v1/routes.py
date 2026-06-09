"""
=============================================================================
backend/app/api/v1/routes.py — All API Endpoints
=============================================================================
ENDPOINTS:
  GET  /api/v1/health           → Health check + model status
  POST /api/v1/predict          → Full prediction pipeline
  POST /api/v1/explain          → SHAP + LIME explanation
  POST /api/v1/analyze-url      → Fetch URL + predict
  POST /api/v1/verify           → Fact-check only
  GET  /api/v1/source/{domain}  → Source credibility lookup

ARCHITECTURE:
  Each route handler is thin — it delegates to a service function.
  This keeps routes readable and business logic testable independently.
=============================================================================
"""
import os
import sys
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends, status
from fastapi.responses import JSONResponse

# Path fix for importing ML modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))

from backend.app.schemas.prediction import (
    PredictTextRequest, AnalyzeURLRequest, ExplainRequest,
    PredictionResponse, ExplanationResponse, HealthResponse,
)
from backend.app.core.config import get_settings
from backend.app.services    import prediction_service, explanation_service, url_service

log = logging.getLogger(__name__)
router = APIRouter()


# =============================================================================
# GET /health
# =============================================================================
@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns API status and which ML models are loaded.",
    tags=["System"],
)
async def health_check():
    """
    Health check endpoint.
    Used by Docker health checks, monitoring systems, and load balancers
    to know if the service is running correctly.
    """
    settings = get_settings()
    models = prediction_service.get_model_status()

    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        models_loaded=models,
    )


# =============================================================================
# POST /predict  (Main endpoint)
# =============================================================================
@router.post(
    "/predict",
    summary="Predict if news is real or fake",
    description=(
        "Accepts news text and optional URL. "
        "Runs text heuristics, fact verification, and source credibility scoring. "
        "Returns a unified trust score and detailed breakdown."
    ),
    tags=["Prediction"],
    status_code=status.HTTP_200_OK,
)
async def predict(request: PredictTextRequest):
    """
    MAIN PREDICTION ENDPOINT — uses demo predictor (heuristics + source DB + Wikipedia)
    when full ML models are not yet trained.
    """
    try:
        log.info(f"POST /predict | text_len={len(request.text)} | url={request.url}")

        from backend.app.services.demo_predictor import run_demo_prediction
        result = await run_demo_prediction(
            text=request.text,
            url=request.url,
        )
        return result

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        log.error(f"/predict error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


# =============================================================================
# POST /explain
# =============================================================================
@router.post(
    "/explain",
    summary="Get SHAP + LIME explanation for a prediction",
    description="Returns word-level importance scores showing WHY the model predicted fake or real.",
    tags=["Explanation"],
)
async def explain(request: ExplainRequest):
    """
    EXPLAINABILITY ENDPOINT
    
    Returns:
      - SHAP values: which words push toward FAKE vs REAL
      - LIME highlights: word-by-word color coding for the frontend
      - Merged word importance: combined ranking from both methods
    """
    try:
        log.info(f"POST /explain | method={request.method} | text_len={len(request.text)}")
        result = await explanation_service.explain(request.text, method=request.method)
        return result

    except Exception as e:
        log.error(f"/explain error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Explanation service error.")


# =============================================================================
# POST /analyze-url
# =============================================================================
@router.post(
    "/analyze-url",
    summary="Fetch and analyze a news article from URL",
    description="Scrapes the article at the given URL, extracts the main content, then runs the full prediction pipeline.",
    tags=["Prediction"],
)
async def analyze_url(request: AnalyzeURLRequest):
    """
    URL ANALYSIS ENDPOINT
    
    Steps:
      1. Fetch the webpage
      2. Extract main article text (removes ads, nav, footers)
      3. Run full prediction pipeline with URL credibility bonus
    """
    try:
        log.info(f"POST /analyze-url | url={request.url}")
        result = await url_service.fetch_and_predict(request.url)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.error(f"/analyze-url error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="URL analysis failed.")


# =============================================================================
# POST /verify  (Fact-check only)
# =============================================================================
@router.post(
    "/verify",
    summary="Run fact verification only",
    description="Extracts claims and verifies them against Wikipedia and fact-checking APIs.",
    tags=["Fact Check"],
)
async def verify(request: PredictTextRequest):
    """
    FACT VERIFICATION ONLY ENDPOINT
    Returns claim-by-claim verdicts without the full ML prediction.
    """
    try:
        log.info(f"POST /verify | text_len={len(request.text)}")
        result = await prediction_service.run_fact_check_only(request.text)
        return result
    except Exception as e:
        log.error(f"/verify error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Fact verification failed.")


# =============================================================================
# GET /source/{domain}
# =============================================================================
@router.get(
    "/source/{domain:path}",
    summary="Get source credibility for a domain",
    description="Returns the credibility score and tier for a news domain.",
    tags=["Source Credibility"],
)
async def get_source_credibility(domain: str):
    """
    SOURCE CREDIBILITY LOOKUP
    Example: GET /api/v1/source/reuters.com
    """
    try:
        result = prediction_service.get_source_score(domain)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
