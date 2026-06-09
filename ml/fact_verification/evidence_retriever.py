"""
=============================================================================
PHASE 4 — evidence_retriever.py
=============================================================================
PURPOSE:
  Given a search query (from ClaimExtractor), retrieve relevant evidence
  from trusted external sources.

SOURCES (in order of reliability):
  1. Google Fact Check Tools API  — professional fact-checkers (most reliable)
  2. Wikipedia API                — encyclopedic factual knowledge
  3. DuckDuckGo Instant Answer    — fallback when no API key

WHY MULTIPLE SOURCES?
  No single source is complete. Wikipedia may not have breaking news.
  Fact Check API only covers politically checked claims.
  DuckDuckGo covers everything but with lower reliability.
  We aggregate all three and weight them differently in the scorer.

EVIDENCE STRUCTURE:
  Each piece of evidence is a dict with:
    - source    : "wikipedia" | "google_fact_check" | "duckduckgo"
    - title     : Headline/article title
    - text      : Relevant content snippet
    - url       : Source URL for citation
    - credibility: Source reliability score (0.0 - 1.0)
    - rating    : Fact-check rating if from Google FC API (e.g. "False")

CACHING:
  API responses are cached to disk to avoid hitting rate limits during
  development. Production systems would use Redis for this.
=============================================================================
"""

import os
import json
import time
import hashlib
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, field

import requests

sys_path_fix = os.path.dirname(os.path.abspath(__file__))

log = logging.getLogger(__name__)


# =============================================================================
# Data Class for Evidence
# =============================================================================

@dataclass
class Evidence:
    """
    A single piece of retrieved evidence from an external source.

    Attributes:
        source:      Where this evidence came from (wikipedia, google_fact_check, duckduckgo)
        title:       Title of the source article/page
        text:        Relevant text snippet (the evidence content)
        url:         URL of the source for citation
        credibility: How reliable is this source? (0.0 = unreliable, 1.0 = very reliable)
        rating:      Fact-check rating if available (e.g., "False", "Mostly True")
        claim_query: The query that was used to find this evidence
    """
    source:      str
    title:       str
    text:        str
    url:         str
    credibility: float
    rating:      Optional[str] = None
    claim_query: str           = ""

    def to_dict(self) -> dict:
        return {
            "source":      self.source,
            "title":       self.title,
            "text":        self.text[:500],   # Truncate for storage
            "url":         self.url,
            "credibility": self.credibility,
            "rating":      self.rating,
            "claim_query": self.claim_query,
        }


# =============================================================================
# Cache Manager
# =============================================================================

class EvidenceCache:
    """
    Simple disk-based cache for API responses.
    Stores JSON files keyed by a hash of the search query.

    WHY CACHE?
    • Wikipedia and Google APIs have rate limits
    • During development, you'll test the same articles many times
    • Cache avoids redundant network calls
    In production: replace with Redis or Memcached for distributed caching.
    """

    def __init__(self, cache_dir: str, ttl_hours: int = 24):
        self.cache_dir = cache_dir
        self.ttl_sec   = ttl_hours * 3600
        os.makedirs(cache_dir, exist_ok=True)

    def _key(self, query: str, source: str) -> str:
        """Generate a filesystem-safe cache key from query + source."""
        raw = f"{source}::{query.lower().strip()}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, query: str, source: str) -> Optional[list]:
        """Return cached evidence list, or None if not found/expired."""
        path = os.path.join(self.cache_dir, f"{self._key(query, source)}.json")
        if not os.path.exists(path):
            return None

        # Check TTL
        age_sec = time.time() - os.path.getmtime(path)
        if age_sec > self.ttl_sec:
            os.remove(path)
            return None

        with open(path) as f:
            return json.load(f)

    def set(self, query: str, source: str, data: list):
        """Cache an evidence list to disk."""
        path = os.path.join(self.cache_dir, f"{self._key(query, source)}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)


# =============================================================================
# Wikipedia Retriever
# =============================================================================

class WikipediaRetriever:
    """
    Retrieve evidence from Wikipedia using the public MediaWiki REST API.
    No API key required — Wikipedia is freely accessible.

    Wikipedia API endpoint used:
      https://en.wikipedia.org/api/rest_v1/page/summary/{title}
      https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={query}
    """

    BASE_URL    = "https://en.wikipedia.org/w/api.php"
    SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"

    def retrieve(self, query: str, max_results: int = 3, timeout: int = 5) -> List[Evidence]:
        """
        Search Wikipedia for the query and return evidence from top articles.

        Steps:
          1. Search Wikipedia for articles matching the query
          2. For each result, fetch the article summary
          3. Wrap in Evidence objects

        Returns:
            List of Evidence objects from Wikipedia
        """
        evidences = []
        try:
            # Step 1: Search Wikipedia
            search_params = {
                "action":   "query",
                "list":     "search",
                "srsearch": query,
                "srlimit":  max_results,
                "format":   "json",
                "utf8":     1,
            }
            response = requests.get(
                self.BASE_URL,
                params=search_params,
                timeout=timeout,
                headers={"User-Agent": "FakeNewsDetector/1.0 (academic research)"},
            )
            response.raise_for_status()
            search_results = response.json().get("query", {}).get("search", [])

            # Step 2: Fetch summary for each result
            for result in search_results[:max_results]:
                title = result.get("title", "")
                try:
                    summary_url = self.SUMMARY_URL.format(
                        requests.utils.quote(title)
                    )
                    s_resp = requests.get(
                        summary_url, timeout=timeout,
                        headers={"User-Agent": "FakeNewsDetector/1.0"},
                    )
                    s_resp.raise_for_status()
                    data = s_resp.json()

                    extract = data.get("extract", "")
                    if extract and len(extract) > 50:
                        evidences.append(Evidence(
                            source="wikipedia",
                            title=data.get("title", title),
                            text=extract[:1000],   # First 1000 chars of summary
                            url=data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                            credibility=0.80,      # Wikipedia is generally reliable
                            claim_query=query,
                        ))
                except Exception as e:
                    log.debug(f"Failed to fetch Wikipedia summary for '{title}': {e}")
                    continue

        except requests.exceptions.Timeout:
            log.warning(f"Wikipedia API timed out for query: {query[:50]}")
        except requests.exceptions.RequestException as e:
            log.warning(f"Wikipedia API error: {e}")

        log.debug(f"Wikipedia: found {len(evidences)} results for '{query[:50]}'")
        return evidences


# =============================================================================
# Google Fact Check API Retriever
# =============================================================================

class GoogleFactCheckRetriever:
    """
    Retrieve fact-check verdicts from the Google Fact Check Tools API.

    This API returns results from professional fact-checking organizations
    like PolitiFact, Snopes, FactCheck.org, AP Fact Check, etc.

    API key required:
      https://console.cloud.google.com/apis/library/factchecktools.googleapis.com
      (Free tier: 1,000 requests/day)

    API Response structure:
      {
        "claims": [{
          "text": "The claim that was fact-checked",
          "claimant": "Who made the claim",
          "claimReview": [{
            "publisher": { "name": "PolitiFact" },
            "url": "https://...",
            "title": "PolitiFact fact-check title",
            "textualRating": "False",   ← The verdict!
          }]
        }]
      }
    """

    BASE_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

    # Map common fact-check ratings to numeric scores
    # 1.0 = true, 0.5 = mixed, 0.0 = false
    RATING_TO_SCORE = {
        "true":         1.0,
        "mostly true":  0.8,
        "half true":    0.5,
        "mostly false": 0.2,
        "false":        0.0,
        "pants on fire":0.0,
        "incorrect":    0.0,
        "correct":      1.0,
        "misleading":   0.2,
        "unproven":     0.4,
        "unverified":   0.4,
        "disputed":     0.3,
    }

    def __init__(self, api_key: str = ""):
        self.api_key = api_key

    def is_available(self) -> bool:
        """Returns True if an API key is configured."""
        return bool(self.api_key)

    def get_rating_score(self, rating: str) -> float:
        """Convert a textual rating like 'Mostly False' to a float score."""
        if not rating:
            return 0.5   # Unknown
        rating_lower = rating.lower().strip()
        for key, score in self.RATING_TO_SCORE.items():
            if key in rating_lower:
                return score
        return 0.4   # Default for unrecognized ratings

    def retrieve(self, query: str, max_results: int = 3, timeout: int = 5) -> List[Evidence]:
        """
        Search the Google Fact Check API for fact-checks matching the query.

        Returns:
            List of Evidence objects from professional fact-checkers
        """
        if not self.is_available():
            log.debug("Google Fact Check API key not configured. Skipping.")
            return []

        evidences = []
        try:
            params = {
                "query":      query,
                "key":        self.api_key,
                "pageSize":   max_results,
                "languageCode": "en",
            }
            response = requests.get(self.BASE_URL, params=params, timeout=timeout)
            response.raise_for_status()
            data = response.json()

            for claim_data in data.get("claims", []):
                claim_text = claim_data.get("text", "")
                reviews = claim_data.get("claimReview", [])

                for review in reviews[:1]:   # Take first review per claim
                    publisher   = review.get("publisher", {}).get("name", "Unknown")
                    review_url  = review.get("url", "")
                    review_title = review.get("title", "")
                    rating      = review.get("textualRating", "")
                    rating_score = self.get_rating_score(rating)

                    evidence_text = (
                        f"Fact-checker: {publisher}\n"
                        f"Claim checked: {claim_text}\n"
                        f"Verdict: {rating}\n"
                        f"Review: {review_title}"
                    )

                    evidences.append(Evidence(
                        source="google_fact_check",
                        title=f"{publisher}: {rating}",
                        text=evidence_text,
                        url=review_url,
                        credibility=0.95,    # Professional fact-checkers are very reliable
                        rating=rating,
                        claim_query=query,
                    ))

        except requests.exceptions.Timeout:
            log.warning(f"Google Fact Check API timed out for query: {query[:50]}")
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 403:
                log.warning("Google Fact Check API: Invalid or expired API key.")
            else:
                log.warning(f"Google Fact Check API HTTP error: {e}")
        except requests.exceptions.RequestException as e:
            log.warning(f"Google Fact Check API error: {e}")

        log.debug(f"Google FC: found {len(evidences)} results for '{query[:50]}'")
        return evidences


# =============================================================================
# DuckDuckGo Fallback Retriever
# =============================================================================

class DuckDuckGoRetriever:
    """
    Retrieve evidence using DuckDuckGo Instant Answer API.
    No API key required — completely free but rate-limited.

    DDG Instant Answer API:
      https://api.duckduckgo.com/?q={query}&format=json&no_html=1

    Note: DDG returns pre-selected "instant answers" (Wikipedia excerpts,
    structured data) — not full web search results.
    Use as a fallback when Google FC API is unavailable.
    """

    BASE_URL = "https://api.duckduckgo.com/"

    def retrieve(self, query: str, max_results: int = 3, timeout: int = 8) -> List[Evidence]:
        """Retrieve DDG instant answers for the query."""
        evidences = []
        try:
            params = {
                "q":        query,
                "format":   "json",
                "no_html":  1,
                "skip_disambig": 1,
            }
            response = requests.get(self.BASE_URL, params=params, timeout=timeout,
                                     headers={"User-Agent": "FakeNewsDetector/1.0"})
            response.raise_for_status()
            data = response.json()

            # Abstract (the main answer)
            abstract = data.get("AbstractText", "")
            abstract_url = data.get("AbstractURL", "")
            if abstract and len(abstract) > 50:
                evidences.append(Evidence(
                    source="duckduckgo",
                    title=data.get("Heading", query),
                    text=abstract[:800],
                    url=abstract_url,
                    credibility=0.60,   # DDG aggregates from Wikipedia — moderate reliability
                    claim_query=query,
                ))

            # Related topics
            for topic in data.get("RelatedTopics", [])[:max_results - 1]:
                if isinstance(topic, dict) and topic.get("Text"):
                    evidences.append(Evidence(
                        source="duckduckgo",
                        title=topic.get("Text", "")[:60],
                        text=topic.get("Text", "")[:500],
                        url=topic.get("FirstURL", ""),
                        credibility=0.50,
                        claim_query=query,
                    ))

        except requests.exceptions.Timeout:
            log.warning(f"DuckDuckGo timed out for query: {query[:50]}")
        except requests.exceptions.RequestException as e:
            log.warning(f"DuckDuckGo error: {e}")

        log.debug(f"DuckDuckGo: found {len(evidences)} results for '{query[:50]}'")
        return evidences


# =============================================================================
# EvidenceRetriever — Main orchestrator
# =============================================================================

class EvidenceRetriever:
    """
    Main evidence retrieval orchestrator.
    Queries all available sources and returns combined results.

    Usage:
        retriever = EvidenceRetriever(google_api_key="YOUR_KEY")
        evidence_list = retriever.retrieve("Biden signed Inflation Reduction Act 2022")
    """

    def __init__(
        self,
        google_api_key: str = "",
        cache_dir: str = ".cache",
        use_cache: bool = True,
    ):
        self.wikipedia = WikipediaRetriever()
        self.google_fc = GoogleFactCheckRetriever(api_key=google_api_key)
        self.duckduckgo = DuckDuckGoRetriever()
        self.cache = EvidenceCache(cache_dir) if use_cache else None

        log.info(f"EvidenceRetriever initialized.")
        log.info(f"  Wikipedia:      ✅ enabled (no key needed)")
        log.info(f"  Google FC API:  {'✅ enabled' if google_api_key else '❌ disabled (no API key)'}")
        log.info(f"  DuckDuckGo:     ✅ enabled (fallback)")
        log.info(f"  Cache:          {'✅ enabled' if use_cache else '❌ disabled'}")

    def retrieve(self, query: str, max_per_source: int = 2) -> List[Evidence]:
        """
        Retrieve evidence from all available sources for a given query.

        Args:
            query:          Search query (from ClaimExtractor.search_query)
            max_per_source: Max results to fetch per source

        Returns:
            Combined list of Evidence objects from all sources
        """
        all_evidence = []

        # ── Source 1: Google Fact Check API (highest credibility) ────────────
        cache_key = ("google_fc", query)
        if self.cache:
            cached = self.cache.get(query, "google_fc")
            if cached:
                log.debug(f"Cache hit: google_fc for '{query[:40]}'")
                all_evidence.extend([Evidence(**e) for e in cached])
            else:
                evidence = self.google_fc.retrieve(query, max_per_source)
                if self.cache and evidence:
                    self.cache.set(query, "google_fc", [e.to_dict() for e in evidence])
                all_evidence.extend(evidence)
        else:
            all_evidence.extend(self.google_fc.retrieve(query, max_per_source))

        # ── Source 2: Wikipedia ───────────────────────────────────────────────
        if self.cache:
            cached = self.cache.get(query, "wikipedia")
            if cached:
                log.debug(f"Cache hit: wikipedia for '{query[:40]}'")
                all_evidence.extend([Evidence(**e) for e in cached])
            else:
                evidence = self.wikipedia.retrieve(query, max_per_source)
                if evidence:
                    self.cache.set(query, "wikipedia", [e.to_dict() for e in evidence])
                all_evidence.extend(evidence)
        else:
            all_evidence.extend(self.wikipedia.retrieve(query, max_per_source))

        # ── Source 3: DuckDuckGo (fallback) ──────────────────────────────────
        if len(all_evidence) < 2:   # Only use DDG if other sources gave little
            if self.cache:
                cached = self.cache.get(query, "duckduckgo")
                if cached:
                    all_evidence.extend([Evidence(**e) for e in cached])
                else:
                    evidence = self.duckduckgo.retrieve(query, max_per_source)
                    if evidence:
                        self.cache.set(query, "duckduckgo", [e.to_dict() for e in evidence])
                    all_evidence.extend(evidence)
            else:
                all_evidence.extend(self.duckduckgo.retrieve(query, max_per_source))

        log.info(f"Retrieved {len(all_evidence)} evidence pieces for: '{query[:60]}'")
        return all_evidence


# =============================================================================
# Quick self-test
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    retriever = EvidenceRetriever(
        google_api_key=os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),
        cache_dir=".cache_test",
        use_cache=True,
    )

    test_queries = [
        "Biden Inflation Reduction Act signed 2022",
        "COVID-19 vaccine microchip 5G conspiracy",
        "Apple iPhone sales record 2023",
    ]

    for query in test_queries:
        print(f"\n{'─'*60}")
        print(f"Query: {query}")
        print(f"{'─'*60}")
        evidence_list = retriever.retrieve(query, max_per_source=2)
        for e in evidence_list:
            print(f"\n  [{e.source}] credibility={e.credibility}")
            print(f"  Title: {e.title[:70]}")
            print(f"  Text : {e.text[:150]}...")
            if e.rating:
                print(f"  Verdict: {e.rating}")
            print(f"  URL  : {e.url[:80]}")
