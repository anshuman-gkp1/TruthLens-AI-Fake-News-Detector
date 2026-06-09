"""
backend/app/schemas/prediction.py
Pydantic models for request/response validation.
FastAPI uses these for automatic docs, validation, and serialization.
"""
from pydantic import BaseModel, Field, HttpUrl, field_validator
from typing import Optional, List, Dict
from enum import Enum


class Verdict(str, Enum):
    REAL         = "REAL"
    LIKELY_REAL  = "LIKELY_REAL"
    UNCERTAIN    = "UNCERTAIN"
    LIKELY_FAKE  = "LIKELY_FAKE"
    FAKE         = "FAKE"


# ─── Request schemas ─────────────────────────────────────────────────────────

class PredictTextRequest(BaseModel):
    """Request body for POST /predict"""
    text: str = Field(..., min_length=10, max_length=50000,
                      description="News article text to analyze")
    url:  Optional[str] = Field(None, description="Optional source URL for credibility check")
    run_fact_check: bool = Field(True, description="Whether to run fact verification (slower)")

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v):
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace only")
        return v.strip()

    model_config = {"json_schema_extra": {
        "example": {
            "text": "The Federal Reserve raised interest rates by 25 basis points...",
            "url":  "https://reuters.com/article/123",
            "run_fact_check": True
        }
    }}


class AnalyzeURLRequest(BaseModel):
    """Request body for POST /analyze-url"""
    url: str = Field(..., description="URL of the news article to fetch and analyze")


class ExplainRequest(BaseModel):
    """Request body for POST /explain"""
    text:   str = Field(..., min_length=10, max_length=10000)
    method: str = Field("both", description="'shap', 'lime', or 'both'")

    @field_validator("method")
    @classmethod
    def valid_method(cls, v):
        if v not in ("shap", "lime", "both"):
            raise ValueError("method must be 'shap', 'lime', or 'both'")
        return v


# ─── Response schemas ─────────────────────────────────────────────────────────

class ScoreBreakdown(BaseModel):
    ml_score:         float
    bert_score:       float
    baseline_score:   float
    fact_check_score: float
    source_score:     float


class SourceInfo(BaseModel):
    domain:  str
    verdict: str
    score:   float


class FactCheckInfo(BaseModel):
    verdict:            str
    claims_checked:     int
    claims_supported:   int
    claims_contradicted: int


class ClaimResult(BaseModel):
    claim:               str
    verdict:             str
    similarity_score:    float
    fact_check_rating:   Optional[str]
    best_evidence_url:   str
    explanation:         str


class PredictionResponse(BaseModel):
    """Response for POST /predict"""
    final_score:       float
    final_verdict:     Verdict
    final_confidence:  float
    is_fake:           bool
    scores:            ScoreBreakdown
    source:            SourceInfo
    fact_check:        FactCheckInfo
    claim_results:     List[ClaimResult] = []
    evidence_urls:     List[str]         = []
    explanation:       str
    processing_time_ms: float


class WordImportance(BaseModel):
    word:  str
    score: float
    color: str   # "red" | "green" | "gray"
    label: str   # "FAKE indicator" | "REAL indicator"


class ExplanationResponse(BaseModel):
    """Response for POST /explain"""
    text_preview:          str
    method:                str
    top_fake_words:        List[tuple]
    top_real_words:        List[tuple]
    lime_highlights:       List[WordImportance]
    merged_word_importance: Dict[str, float]
    explanation_text:      str
    prediction_prob:       Dict[str, float]


class HealthResponse(BaseModel):
    status:  str
    version: str
    models_loaded: Dict[str, bool]
