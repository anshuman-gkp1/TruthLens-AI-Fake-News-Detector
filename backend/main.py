"""
=============================================================================
backend/main.py — FastAPI Application Entry Point
=============================================================================
"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.core.config    import get_settings
from backend.app.api.v1.routes  import router as v1_router

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
log = logging.getLogger(__name__)


# =============================================================================
# Lifespan (startup + shutdown events)
# =============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Code before `yield` runs at startup.
    Code after `yield` runs at shutdown.

    We pre-load heavy ML models at startup so the first request
    isn't slow due to model loading.
    """
    log.info("=" * 60)
    log.info("🚀 Fake News Detection API — Starting Up")
    log.info("=" * 60)
    settings = get_settings()
    log.info(f"  Version: {settings.APP_VERSION}")
    log.info(f"  Debug  : {settings.DEBUG}")

    # Initialize Database
    try:
        from database.session import init_db
        init_db()
        log.info("  ✅ Database initialized")
    except Exception as e:
        log.warning(f"  ⚠️  Database init failed: {e}")

    # Pre-warm source scorer (fast)
    try:
        from ml.source_credibility.credibility_scorer import SourceCredibilityScorer
        _ = SourceCredibilityScorer()
        log.info("  ✅ Source credibility scorer loaded")
    except Exception as e:
        log.warning(f"  ⚠️  Source scorer unavailable: {e}")

    # Pre-warm baseline model (fast)
    try:
        from ml.baseline.predict import get_pipeline
        _ = get_pipeline()
        log.info("  ✅ Baseline ML model loaded")
    except Exception as e:
        log.warning(f"  ⚠️  Baseline model unavailable: {e}")

    log.info("  Server ready — accepting requests")
    log.info("=" * 60)

    yield  # ← Server runs here

    log.info("🛑 Fake News Detection API — Shutting Down")


# =============================================================================
# Create FastAPI app
# =============================================================================
settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "AI-powered Fake News Detection API. "
        "Combines BERT text classification, fact verification, "
        "and source credibility analysis into a unified trust score."
    ),
    docs_url="/docs",       # Swagger UI at http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc at http://localhost:8000/redoc
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# =============================================================================
# Middleware
# =============================================================================

# CORS — allows the React frontend (localhost:3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add X-Process-Time header to every response."""
    start = time.time()
    response = await call_next(request)
    elapsed = round((time.time() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error": str(exc)},
    )

# =============================================================================
# Register routers
# =============================================================================
app.include_router(v1_router, prefix=settings.API_V1_PREFIX)


# =============================================================================
# Root redirect
# =============================================================================
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Fake News Detection API", "docs": "/docs", "version": settings.APP_VERSION}


# =============================================================================
# Run locally
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,   # Auto-reload on code changes (dev only)
        log_level="info",
    )
