"""
=============================================================================
PHASE 5 — credibility_scorer.py
=============================================================================
PURPOSE:
  Given a URL (or domain name), produce a credibility score (0.0 → 1.0).

SCORING ALGORITHM (in order of priority):
  1. Database lookup          → exact domain match (most accurate)
  2. TLD analysis            → .gov, .edu = high; .xyz = suspicious
  3. Suspicious pattern check → known fake-news URL patterns
  4. Trusted indicator check  → known trusted domain patterns
  5. Heuristic features       → age signals from domain structure
  6. Default unknown score    → 0.45 (slight suspicion for unknowns)

OUTPUT:
  SourceCredibilityResult {
    domain:          "reuters.com"
    score:           0.98
    tier:            1
    label:           "Reuters — International News Agency"
    verdict:         "HIGHLY_CREDIBLE"
    in_database:     True
    suspicious_flags: []
    trusted_flags:   ["Known credible source: Reuters"]
  }
=============================================================================
"""

import os
import re
import sys
import json
import logging
from dataclasses import dataclass, field
from typing      import List, Optional
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.source_credibility.config import (
    CREDIBILITY_THRESHOLDS, SUSPICIOUS_URL_PATTERNS,
    TRUSTED_INDICATORS, PATHS, LOG_CONFIG
)

log = logging.getLogger(__name__)


# =============================================================================
# Data Class
# =============================================================================

@dataclass
class SourceCredibilityResult:
    """Result of scoring a single domain/URL for credibility."""
    domain:           str
    url:              str              = ""
    score:            float            = 0.45
    tier:             int              = 0        # 0 = unknown, 1-5 = tier
    label:            str              = "Unknown source"
    verdict:          str              = "UNKNOWN"
    in_database:      bool             = False
    suspicious_flags: List[str]        = field(default_factory=list)
    trusted_flags:    List[str]        = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "domain":           self.domain,
            "score":            round(self.score, 4),
            "tier":             self.tier,
            "label":            self.label,
            "verdict":          self.verdict,
            "in_database":      self.in_database,
            "suspicious_flags": self.suspicious_flags,
            "trusted_flags":    self.trusted_flags,
        }


# =============================================================================
# Source Credibility Scorer
# =============================================================================

class SourceCredibilityScorer:
    """
    Scores a news source (URL or domain) for credibility.

    The score is:
      1.0 = Maximally credible (Reuters, AP, WHO)
      0.7 = Generally reliable (major newspapers, broadcasters)
      0.5 = Unknown / neutral
      0.2 = Tabloid / partisan / low quality
      0.0 = Known fake news / conspiracy site

    Usage:
        scorer = SourceCredibilityScorer()
        result = scorer.score_url("https://reuters.com/world/article/123")
        print(result.score, result.verdict)
    """

    def __init__(self, db_path: str = None):
        """
        Load the source credibility database (source_database.json).
        """
        if db_path is None:
            db_path = PATHS["source_db"]

        self._db: dict = {}
        self._load_database(db_path)

    def _load_database(self, path: str):
        """Load source_database.json into memory."""
        if not os.path.exists(path):
            log.warning(f"Source database not found: {path}")
            log.warning("Using heuristics only.")
            return

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        self._db = data.get("sources", {})
        log.info(f"Loaded source database: {len(self._db)} known domains.")

    def _extract_domain(self, url_or_domain: str) -> str:
        """
        Extract the bare domain from a URL or return the domain as-is.

        Examples:
          "https://www.reuters.com/world/us/..."  →  "reuters.com"
          "http://nytimes.com/2023/04/..."        →  "nytimes.com"
          "reuters.com"                           →  "reuters.com"
          ""                                      →  ""
        """
        if not url_or_domain:
            return ""

        url = url_or_domain.strip()

        # If it doesn't look like a URL, treat it as a domain directly
        if not url.startswith("http"):
            url = "https://" + url

        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            # Remove "www." prefix — reuters.com == www.reuters.com
            domain = re.sub(r"^www\.", "", domain)
            # Remove port number if present
            domain = domain.split(":")[0]
            return domain
        except Exception:
            return url_or_domain.lower()

    def _score_by_tld(self, domain: str) -> Optional[float]:
        """
        Score a domain based on its TLD (Top Level Domain).

        .gov → government site → very high credibility
        .edu → educational institution → high credibility
        .org → non-profit → slightly above average (could be advocacy)
        .xyz, .info, .click → commonly used by spam/fake news
        """
        if domain.endswith(".gov"):
            return 0.95
        elif domain.endswith(".edu"):
            return 0.92
        elif domain.endswith(".org"):
            return 0.60   # Could be WHO.int or a conspiracy .org
        elif any(domain.endswith(tld) for tld in [".xyz", ".info", ".click", ".top", ".win"]):
            return 0.15
        return None   # Unknown TLD → no bonus/penalty from TLD alone

    def _check_suspicious_patterns(self, domain: str, url: str) -> List[str]:
        """
        Check for URL patterns commonly associated with fake news.

        Returns a list of warning flags triggered (empty if none).
        """
        flags = []
        text_to_check = (domain + " " + url).lower()

        for pattern in SUSPICIOUS_URL_PATTERNS:
            if pattern.lower() in text_to_check:
                flags.append(f"Suspicious URL pattern: '{pattern}'")

        # Check for impersonation patterns (abc.com.co fakes abc.com)
        # If domain has 3+ dot-separated parts and second-level looks like a major brand:
        parts = domain.split(".")
        if len(parts) >= 3:
            major_brands = ["cnn", "bbc", "abc", "nbc", "cbs", "fox",
                            "reuters", "ap", "nyt", "wsj"]
            second_level = parts[-3] if len(parts) >= 3 else ""
            if second_level in major_brands:
                # e.g. "cnn.com.co" → impersonating cnn.com
                real_domain = f"{second_level}.com"
                if domain != real_domain:
                    flags.append(f"Possible impersonation of {real_domain}")

        # Suspicious word combinations in domain
        suspicious_words = [
            "truth-", "real-news", "breaking-", "alert-", "secret-",
            "hidden-", "exposed-", "uncovered-", "banned-"
        ]
        for word in suspicious_words:
            if word in domain:
                flags.append(f"Clickbait domain pattern: '{word}'")
                break

        return flags

    def _check_trusted_indicators(self, domain: str) -> List[str]:
        """Check if the domain matches known trusted source patterns."""
        flags = []
        for indicator in TRUSTED_INDICATORS:
            if domain.endswith(indicator) or indicator in domain:
                flags.append(f"Trusted indicator: {indicator}")
        return flags

    def _score_to_verdict(self, score: float) -> str:
        """Convert numeric score to human-readable verdict."""
        if score >= CREDIBILITY_THRESHOLDS["very_high"]:
            return "HIGHLY_CREDIBLE"
        elif score >= CREDIBILITY_THRESHOLDS["high"]:
            return "CREDIBLE"
        elif score >= CREDIBILITY_THRESHOLDS["medium"]:
            return "MODERATE"
        elif score >= CREDIBILITY_THRESHOLDS["low"]:
            return "LOW_CREDIBILITY"
        else:
            return "NOT_CREDIBLE"

    def score_url(self, url_or_domain: str) -> SourceCredibilityResult:
        """
        Main scoring function. Score a URL or domain for credibility.

        ALGORITHM (in priority order):
          1. Extract domain from URL
          2. Look up exact domain in our database → return if found
          3. Check for suspicious patterns → apply penalty
          4. Check TLD rules (.gov, .edu, etc.)
          5. Check trusted indicators
          6. Return default unknown score (0.45)

        Args:
            url_or_domain: A URL like "https://reuters.com/..." or just "reuters.com"

        Returns:
            SourceCredibilityResult with score, verdict, and explanation flags
        """
        domain = self._extract_domain(url_or_domain)

        if not domain:
            return SourceCredibilityResult(
                domain="",
                url=url_or_domain,
                score=0.45,
                label="No URL provided",
                verdict="UNKNOWN",
            )

        result = SourceCredibilityResult(domain=domain, url=url_or_domain)

        # ── Priority 1: Exact database lookup ──────────────────────────────────
        if domain in self._db:
            entry = self._db[domain]
            result.score       = entry["score"]
            result.tier        = entry.get("tier", 0)
            result.label       = entry.get("label", domain)
            result.in_database = True
            result.verdict     = self._score_to_verdict(result.score)
            result.trusted_flags = [f"Known source: {result.label}"]
            log.info(f"Source DB match: {domain} → score={result.score:.2f} ({result.verdict})")
            return result

        # ── Priority 2: Suspicious pattern check ───────────────────────────────
        suspicious_flags = self._check_suspicious_patterns(domain, url_or_domain)
        if suspicious_flags:
            result.suspicious_flags = suspicious_flags
            result.score   = 0.12   # Very low — clear red flags
            result.label   = f"Suspicious domain (unknown)"
            result.verdict = "NOT_CREDIBLE"
            log.info(f"Suspicious URL: {domain} → flags: {suspicious_flags}")
            return result

        # ── Priority 3: TLD-based scoring ──────────────────────────────────────
        tld_score = self._score_by_tld(domain)
        if tld_score is not None:
            result.score  = tld_score
            result.label  = f"Domain scored by TLD: {domain.split('.')[-1]}"
            result.verdict = self._score_to_verdict(result.score)
            if tld_score >= 0.80:
                result.trusted_flags = [f"Trusted TLD (.{domain.split('.')[-1]})"]
            log.info(f"TLD scoring: {domain} → score={result.score:.2f}")
            return result

        # ── Priority 4: Trusted indicators ──────────────────────────────────────
        trusted_flags = self._check_trusted_indicators(domain)
        if trusted_flags:
            result.trusted_flags = trusted_flags
            result.score   = 0.80
            result.label   = f"Matches trusted pattern: {domain}"
            result.verdict = "CREDIBLE"
            return result

        # ── Default: Unknown domain ────────────────────────────────────────────
        # We don't know this domain — slight suspicion but not accusatory
        result.score   = CREDIBILITY_THRESHOLDS["unknown"]
        result.label   = f"Unknown domain: {domain}"
        result.verdict = "UNKNOWN"
        result.tier    = 0
        log.info(f"Unknown source: {domain} → default score={result.score:.2f}")
        return result

    def score_batch(self, urls: list) -> list:
        """Score a list of URLs and return a list of SourceCredibilityResult."""
        return [self.score_url(url) for url in urls]


# =============================================================================
# Quick self-test
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scorer = SourceCredibilityScorer()

    test_urls = [
        "https://www.reuters.com/world/us/biden-signs-order-2023",
        "https://apnews.com/article/some-news-story",
        "https://cnn.com/2023/04/breaking-news",
        "https://infowars.com/posts/article-123",
        "https://www.theonion.com/some-satire-article",
        "https://abc.com.co/fake-cnn-clone",
        "https://unknownnewsblog2023.xyz/breaking-truth",
        "https://www.who.int/news/item/covid-update",
        "reuters.com",
        "",
    ]

    print(f"\n{'─'*70}")
    print(f"  {'Domain/URL':<35} {'Score':>7} {'Verdict':<20} {'Flags'}")
    print(f"{'─'*70}")

    for url in test_urls:
        r = scorer.score_url(url)
        flags = ", ".join(r.suspicious_flags[:1]) if r.suspicious_flags else ("✅ " + r.label[:30] if r.in_database else "")
        display_url = (url[:35] + "...") if len(url) > 35 else url
        print(f"  {display_url:<35} {r.score:>7.3f} {r.verdict:<20} {flags}")
