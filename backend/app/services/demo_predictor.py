"""
backend/app/services/demo_predictor.py
─────────────────────────────────────────────────────────────────
Lightweight demo predictor that works WITHOUT trained ML models.
Uses:
  • Heuristic text signals (clickbait patterns, ALL CAPS, exclamations,
    sentence length, citation patterns, journalistic language)
  • Source credibility database (already loaded — 54 known domains)
  • Wikipedia evidence retrieval (live API calls)

This lets the full UI work end-to-end right now, while you train
the real BERT / TF-IDF models in the background.
─────────────────────────────────────────────────────────────────
"""

import re
import os
import sys
import time
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

log = logging.getLogger(__name__)

# ─── Fake news / misinformation signals ──────────────────────────────────────
CLICKBAIT_PATTERNS = [
    r'\b(BREAKING|BOMBSHELL|SHOCKING|EXPOSED|HOAX|BANNED|DELETED)\b',
    r'\b(WAKE UP|THEY HIDE|THEY DONT WANT|TRUTH REVEALED|UNCENSORED)\b',
    r'!!+',
    r'\?\?+',
    r'\b(they|government|elite).{0,25}(don\'t|won\'t|hide|hiding|secret|suppress|suppressing)\b',
    r'\b(miracle cure|banned by|big pharma|deep state|illuminati|chemtrail|microchip|plandemic)\b',
    r'\b(share before|before they delete|spread the word|mainstream media won\'t|msm won\'t)\b',
    r'\b(sheeple|wake up people|open your eyes|red pill|truth bomb)\b',
    r'\b(false flag|crisis actor|new world order|lizard people|flat earth|satanic|cabal)\b',
    r'\b(100% proof|absolute proof|smoking gun|game over|everything you know is wrong)\b',
]

# Strong credibility / journalistic signals
CREDIBILITY_PATTERNS = [
    r'\b(according to|reported by|said in a (statement|press release)|confirmed by|announced)\b',
    r'\b(study|research|survey|analysis|report|findings|data|statistics)\b',
    r'\b(percent|per cent|million|billion|thousand|hundred)\b',
    r'\b(officials?|spokesperson|representative|minister|president|senator|secretary|director)\b',
    r'\b(reuters|associated press|ap news|bbc|new york times|washington post|guardian)\b',
    r'\b(peer.?reviewed|published in|journal of|nature|science|lancet|nejm)\b',
    r'\b(court|judiciary|ruling|verdict|legislation|amendment|statute|regulation)\b',
    r'\b(university|professor|dr\.|ph\.?d|researcher|scientist|expert)\b',
    r'\b(quarter|fiscal year|earnings|revenue|profit|gdp|inflation|unemployment)\b',
]

# Additional fake news linguistic markers
SENSATIONALISM_PATTERNS = [
    r'\b(MUST READ|MUST SHARE|URGENT|ALERT|WARNING|DANGER)\b',
    r'\[WATCH\]|\[VIDEO\]|\[PROOF\]|\[PHOTOS\]',
    r'\b(they\'re lying|we\'re being lied to|don\'t believe|questioning the|regime)\b',
    r'\b(globalist|deep state|shadow government|puppet|shill|controlled opposition)\b',
]

# Journalistic structure indicators
JOURNALISTIC_PATTERNS = [
    r'\b(on (monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b',
    r'\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}',
    r'\b(said|stated|added|noted|told reporters|told journalists|wrote|explained)\b',
    r'\b(the (company|government|department|agency|organization|institution))\b',
    r'"[^"]{10,150}"',   # quoted text — journalistic attribution
    r'\(\d{4}\)',        # year citations like (2023)
]


def compute_heuristic_score(text: str) -> dict:
    """
    Score text on fake/real signals using regex heuristics.
    Returns a score 0.0 (fake) → 1.0 (real) and matched signals.
    """
    text_check = text[:5000]

    # ── Basic stats ────────────────────────────────────────────────────────────
    words = text_check.split()
    total_words = max(len(words), 1)

    # ALL CAPS words (fake news often shouts)
    caps_words = [w for w in words if w.isupper() and len(w) > 3]
    caps_ratio = len(caps_words) / total_words

    # Exclamation marks per 100 chars
    exclaim_count = text_check.count('!')
    exclaim_ratio = exclaim_count / max(len(text_check) / 100, 1)

    # Question marks (sensational "??")
    double_question = len(re.findall(r'\?\?+', text_check))

    # Average sentence length (longer = more journalistic)
    sentences = [s.strip() for s in re.split(r'[.!?]+', text_check) if len(s.strip()) > 10]
    avg_sentence_len = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)

    # ── Pattern matching ───────────────────────────────────────────────────────
    clickbait_hits = 0
    clickbait_found = []
    for pat in CLICKBAIT_PATTERNS:
        matches = re.findall(pat, text_check, re.IGNORECASE)
        if matches:
            clickbait_hits += len(matches)
            clickbait_found.append(str(matches[0])[:30])

    sensationalism_hits = 0
    for pat in SENSATIONALISM_PATTERNS:
        matches = re.findall(pat, text_check, re.IGNORECASE)
        sensationalism_hits += len(matches)

    credibility_hits = 0
    credibility_found = []
    for pat in CREDIBILITY_PATTERNS:
        matches = re.findall(pat, text_check, re.IGNORECASE)
        if matches:
            credibility_hits += len(matches)
            credibility_found.append(str(matches[0])[:30])

    journalistic_hits = 0
    for pat in JOURNALISTIC_PATTERNS:
        matches = re.findall(pat, text_check, re.IGNORECASE)
        journalistic_hits += len(matches)

    # ── Scoring ────────────────────────────────────────────────────────────────
    # Start neutral
    score = 0.50

    # --- FAKE signals (penalties) ---
    # ALL CAPS words: very strong fake indicator
    score -= min(caps_ratio * 3.0, 0.30)

    # Excessive exclamation marks
    score -= min(exclaim_ratio * 0.10, 0.20)

    # Double question marks
    score -= min(double_question * 0.05, 0.10)

    # Clickbait language — each hit is a strong penalty
    score -= min(clickbait_hits * 0.08, 0.35)

    # Sensationalism
    score -= min(sensationalism_hits * 0.06, 0.15)

    # Short sentences = emotional, reactive writing
    # Note: skip this check for very short texts (headlines) — they are naturally short
    if total_words > 30:
        if avg_sentence_len < 8:
            score -= 0.10
        elif avg_sentence_len < 12:
            score -= 0.05

    # Headline / very short text logic:
    # A headline with ZERO fake signals should not be penalised.
    # Only penalise if it's short AND has fake markers.
    is_headline = total_words < 40
    has_fake_signals = (clickbait_hits + sensationalism_hits) > 0 or caps_ratio > 0.15 or exclaim_ratio > 1.5
    if is_headline and not has_fake_signals:
        # Clean headline — give a small credibility nudge (neutral-to-slightly-real)
        score += 0.05
    elif is_headline and has_fake_signals:
        # Fake-looking headline — extra penalty
        score -= 0.08

    # --- REAL signals (boosts) ---
    # Credibility language
    score += min(credibility_hits * 0.05, 0.30)

    # Journalistic structure (dates, attribution, quotes)
    score += min(journalistic_hits * 0.04, 0.25)

    # Long-form writing = more likely real
    if total_words > 200:
        score += 0.05
    if total_words > 400:
        score += 0.05

    # Long sentences = more analytical/journalistic
    if avg_sentence_len > 18:
        score += 0.08
    elif avg_sentence_len > 14:
        score += 0.04

    # ── Clamp to [0.05, 0.95] ─────────────────────────────────────────────────
    score = round(max(0.05, min(0.95, score)), 4)

    return {
        "score":              score,
        "caps_ratio":         round(caps_ratio, 3),
        "exclaim_ratio":      round(exclaim_ratio, 3),
        "clickbait_hits":     clickbait_hits,
        "clickbait_signals":  clickbait_found[:5],
        "credibility_hits":   credibility_hits,
        "journalistic_hits":  journalistic_hits,
        "avg_sentence_len":   round(avg_sentence_len, 1),
        "total_words":        total_words,
    }


async def run_demo_prediction(text: str, url: str = None) -> dict:
    """
    Full demo prediction pipeline — no trained models needed.
    Source credibility + heuristic text signals + Wikipedia fact check.
    """
    import asyncio
    start = time.time()

    # ── Signal 1: Text heuristics ─────────────────────────────────────────────
    heuristic = compute_heuristic_score(text)
    ml_score  = heuristic["score"]

    # ── Signal 2: Source credibility ─────────────────────────────────────────
    source_score  = 0.5
    source_result = {"domain": "", "verdict": "UNKNOWN", "score": 0.5}
    if url:
        try:
            from ml.source_credibility.credibility_scorer import SourceCredibilityScorer
            scorer       = SourceCredibilityScorer()
            src          = scorer.score_url(url)
            source_score = src.score
            source_result = src.to_dict()
        except Exception as e:
            log.warning(f"Source scorer error: {e}")

    # ── Signal 3: Quick Wikipedia fact check ─────────────────────────────────
    fact_score    = 0.50
    claim_results = []
    try:
        from ml.fact_verification.claim_extractor import ClaimExtractor
        from ml.fact_verification.evidence_retriever import WikipediaRetriever

        extractor = ClaimExtractor()
        claims    = extractor.extract(text, max_claims=2)

        if claims:
            wiki = WikipediaRetriever()
            for claim in claims[:2]:
                evidence = wiki.retrieve(claim.search_query, max_results=1, timeout=4)
                verdict  = "NOT_FOUND"
                sim      = 0.0
                ev_url   = ""
                if evidence:
                    try:
                        # Recall-based overlap: how many claim words appear in evidence?
                        claim_words = set(re.findall(r'\w+', claim.text.lower()))
                        ev_words    = set(re.findall(r'\w+', evidence[0].text.lower()))
                        if claim_words:
                            overlap = len(claim_words.intersection(ev_words))
                            sim = overlap / len(claim_words)
                        verdict = "SUPPORTED" if sim > 0.4 else "PARTIAL" if sim > 0.2 else "NOT_FOUND"
                        ev_url  = evidence[0].url
                    except Exception as e:
                        log.error(f"Error computing similarity: {e}")

                claim_results.append({
                    "claim":              claim.text[:200],
                    "verdict":            verdict,
                    "similarity_score":   round(sim, 4),
                    "trust_contribution": 0.85 if verdict == "SUPPORTED" else 0.45,
                    "fact_check_rating":  None,
                    "best_evidence_url":  ev_url,
                    "best_evidence_src":  "wikipedia",
                    "explanation":        f"Wikipedia similarity: {sim:.2f}",
                })

            supported = sum(1 for c in claim_results if c["verdict"] == "SUPPORTED")
            partial   = sum(1 for c in claim_results if c["verdict"] == "PARTIAL")

            if supported > 0:
                fact_score = 0.80
            elif partial > 0:
                fact_score = 0.62
            else:
                # No evidence found: neutral (don't penalise, Wikipedia is incomplete)
                fact_score = 0.50

    except Exception as e:
        log.warning(f"Fact check error: {e}")

    # ── Ensemble ─────────────────────────────────────────────────────────────
    # Weights depend on how much text we have:
    #
    #  HEADLINE (< 40 words) + URL:
    #    Source credibility is the most reliable signal — upweight it heavily.
    #    Text heuristic alone can't say much about a 15-word headline.
    #
    #  FULL ARTICLE + URL:
    #    Text heuristic is primary; source gives a bonus.
    #
    #  NO URL:
    #    Text heuristic + fact check only.
    is_short_text = heuristic["total_words"] < 40

    if url and is_short_text:
        # Headline + known source → source is the dominant signal
        w_ml  = 0.25
        w_fc  = 0.25
        w_src = 0.50
    elif url:
        # Full article + source URL
        w_ml  = 0.55
        w_fc  = 0.20
        w_src = 0.25
    else:
        # No URL — rely on text and fact check
        w_ml  = 0.65
        w_fc  = 0.35
        w_src = 0.00

    final_score = (w_ml * ml_score) + (w_fc * fact_score) + (w_src * source_score)
    final_score = round(min(0.97, max(0.03, final_score)), 4)

    # ── Verdict thresholds ────────────────────────────────────────────────────
    if final_score >= 0.72:   verdict = "REAL"
    elif final_score >= 0.56: verdict = "LIKELY_REAL"
    elif final_score >= 0.44: verdict = "UNCERTAIN"
    elif final_score >= 0.28: verdict = "LIKELY_FAKE"
    else:                     verdict = "FAKE"

    # Confidence: distance from the 0.5 midpoint, scaled 0→1
    # A score of 0.72 → confidence = (0.72-0.5)*2 = 0.44 (44%)
    # A score of 0.90 → confidence = (0.90-0.5)*2 = 0.80 (80%)
    # A score of 0.15 → confidence = (0.5-0.15)*2 = 0.70 (70%)
    confidence = round(abs(final_score - 0.5) * 2, 4)
    is_fake    = final_score < 0.50

    # ── Explanation ───────────────────────────────────────────────────────────
    signals = []

    if heuristic["clickbait_hits"] > 0:
        signals.append(f"⚠️  Found {heuristic['clickbait_hits']} clickbait/sensationalist phrase(s): {', '.join(heuristic['clickbait_signals'][:3])}")
    if heuristic["caps_ratio"] > 0.08:
        signals.append(f"⚠️  High ALL-CAPS ratio ({heuristic['caps_ratio']*100:.0f}%) — common in misinformation")
    if heuristic["exclaim_ratio"] > 1.0:
        signals.append(f"⚠️  High exclamation mark usage — emotionally manipulative writing style")
    if heuristic["credibility_hits"] > 2:
        signals.append(f"✅ Contains {heuristic['credibility_hits']} credibility markers (citations, named sources, statistics)")
    if heuristic["journalistic_hits"] > 2:
        signals.append(f"✅ Strong journalistic structure detected (dates, quotes, attributed statements)")
    if heuristic["avg_sentence_len"] > 16:
        signals.append(f"✅ Long average sentence length ({heuristic['avg_sentence_len']:.0f} words) — analytical writing style")
    elif heuristic["avg_sentence_len"] < 10 and heuristic["total_words"] > 30:
        signals.append(f"⚠️  Short average sentence length ({heuristic['avg_sentence_len']:.0f} words) — reactive/emotional style")
    if source_result["domain"]:
        signals.append(f"🌐 Source ({source_result['domain']}): {source_result['verdict']} ({source_score*100:.0f}% credibility)")

    verdict_labels = {
        "REAL":        "✅ This article appears credible and well-sourced.",
        "LIKELY_REAL": "🟡 This article is likely real but some claims are unverified.",
        "UNCERTAIN":   "⚪ We cannot confidently determine if this is real or fake.",
        "LIKELY_FAKE": "🟠 This article shows signs of misinformation.",
        "FAKE":        "🔴 This article is likely fake news.",
    }

    explanation = verdict_labels.get(verdict, "") + "\n\n" + "\n".join(signals)
    explanation += (
        f"\n\n📊 Score Breakdown:"
        f"\n  • Text Analysis : {ml_score:.2f} ({ml_score*100:.0f}% credibility)"
        f"\n  • Fact Check    : {fact_score:.2f} ({fact_score*100:.0f}%)"
        f"\n  • Source        : {source_score:.2f} ({source_score*100:.0f}%)"
        f"\n  • Final Score   : {final_score:.2f} → {verdict}"
        f"\n\n⚠️  Running in DEMO mode (heuristic analysis). Train the BERT model for higher accuracy."
    )

    elapsed = round((time.time() - start) * 1000, 1)

    return {
        "final_score":      final_score,
        "final_verdict":    verdict,
        "final_confidence": confidence,
        "is_fake":          is_fake,
        "scores": {
            "ml_score":         ml_score,
            "bert_score":       ml_score,      # demo — same as heuristic
            "baseline_score":   ml_score,
            "fact_check_score": fact_score,
            "source_score":     source_score,
        },
        "source": {
            "domain":  source_result.get("domain", ""),
            "verdict": source_result.get("verdict", "UNKNOWN"),
            "score":   source_score,
        },
        "fact_check": {
            "verdict":             "WELL_SUPPORTED" if fact_score >= 0.75 else "UNVERIFIED",
            "claims_checked":      len(claim_results),
            "claims_supported":    sum(1 for c in claim_results if c["verdict"] == "SUPPORTED"),
            "claims_contradicted": 0,
        },
        "claim_results":      claim_results,
        "evidence_urls":      [c["best_evidence_url"] for c in claim_results if c.get("best_evidence_url")],
        "explanation":        explanation,
        "processing_time_ms": elapsed,
    }
