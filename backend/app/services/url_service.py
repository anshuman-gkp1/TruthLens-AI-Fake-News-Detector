"""
backend/app/services/url_service.py
Fetch article text from a URL and run the prediction pipeline on it.
"""
import asyncio
import logging
import re
from typing import Optional

import httpx

log = logging.getLogger(__name__)

# Try to use newspaper3k for clean article extraction
try:
    from newspaper import Article
    _NEWSPAPER_AVAILABLE = True
except ImportError:
    _NEWSPAPER_AVAILABLE = False
    log.warning("newspaper3k not installed. pip install newspaper3k lxml")


async def fetch_and_predict(url: str) -> dict:
    """
    Fetch a news article from a URL, extract its text, and run the pipeline.

    Article extraction strategy:
      1. Try newspaper3k (best — handles most major news sites)
      2. Fall back to httpx + regex extraction
    """
    # Validate URL
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid URL: {url}")

    # Fetch and extract text
    article_text = await _extract_article_text(url)

    if not article_text or len(article_text) < 50:
        raise ValueError("Could not extract article text from this URL.")

    # Run full prediction pipeline with the URL for source scoring
    from backend.app.services.prediction_service import run_prediction, _format_prediction_response

    result = await run_prediction(text=article_text, url=url, run_fact_check=True)

    # Add article metadata
    result["source_url"]    = url
    result["extracted_text_preview"] = article_text[:500] + "..."

    return result


async def _extract_article_text(url: str) -> str:
    """Extract clean article text from a URL."""

    # Method 1: newspaper3k (best quality)
    if _NEWSPAPER_AVAILABLE:
        try:
            def _get_article():
                article = Article(url)
                article.download()
                article.parse()
                return article.text

            text = await asyncio.to_thread(_get_article)
            if text and len(text) > 100:
                log.info(f"Extracted {len(text)} chars via newspaper3k from {url}")
                return text
        except Exception as e:
            log.warning(f"newspaper3k failed: {e}")

    # Method 2: Simple httpx + regex extraction
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url, headers={"User-Agent": "FakeNewsDetector/1.0"})
            response.raise_for_status()
            html = response.text

        # Remove script/style tags
        text = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', html, flags=re.DOTALL | re.IGNORECASE)
        # Remove all HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        if len(text) > 200:
            log.info(f"Extracted {len(text)} chars via regex from {url}")
            return text[:5000]   # Limit to 5000 chars

    except Exception as e:
        log.error(f"URL fetch failed: {e}")

    return ""
