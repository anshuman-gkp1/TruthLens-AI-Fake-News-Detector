"""
=============================================================================
PHASE 6 — explainer.py  (SHAP + LIME Explanations)
=============================================================================
WHY EXPLAINABILITY?
  A "black box" ML model is dangerous in production:
  • Users don't trust predictions they can't understand
  • Journalists need to know WHY an article was flagged
  • Regulators require AI decisions to be explainable (EU AI Act)

WHAT THIS MODULE PROVIDES:
  1. SHAP (SHapley Additive exPlanations)
     - Based on game theory (Shapley values)
     - Assigns each word a "contribution" to the final prediction
     - Words pushing toward FAKE get negative values
     - Words pushing toward REAL get positive values
     - Additive: all contributions sum to the final prediction

  2. LIME (Local Interpretable Model-Agnostic Explanations)
     - Creates a LOCAL linear model around the specific input
     - Perturbs words (removes them one by one) and sees how prediction changes
     - Works on ANY model (model-agnostic)
     - Very intuitive: "removing 'hoax' changes score from 0.87 to 0.42"

OUTPUT FORMAT (used by Phase 7 API → Phase 9 Frontend):
  {
    "top_fake_words": [("hoax", 0.42), ("exposed", 0.31), ...],
    "top_real_words": [("reuters", 0.38), ("confirmed", 0.29), ...],
    "word_scores":    {"word": score, ...},  ← for word cloud
    "lime_highlights": [{"word": "hoax", "score": -0.42, "color": "red"}, ...],
    "explanation_text": "The words 'hoax', 'exposed', 'truth' contributed most to..."
  }
=============================================================================
"""

import os
import sys
import logging
import pickle
from typing import List, Dict, Tuple, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

log = logging.getLogger(__name__)

# ─── Optional imports — degrade gracefully ────────────────────────────────────
try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
    log.warning("SHAP not installed: pip install shap")

try:
    from lime.lime_text import LimeTextExplainer
    _LIME_AVAILABLE = True
except ImportError:
    _LIME_AVAILABLE = False
    log.warning("LIME not installed: pip install lime")


# =============================================================================
# SHAP Explainer for TF-IDF + Logistic Regression
# =============================================================================

class SHAPExplainer:
    """
    Computes SHAP values for the baseline TF-IDF + Logistic Regression model.

    WHY SHAP?
    SHAP is mathematically principled (Shapley values from cooperative game theory).
    It guarantees:
      • Efficiency: contributions sum to the difference between prediction and baseline
      • Symmetry: two words with same contribution get same SHAP value
      • Dummy: words with no effect get SHAP value of 0
      • Additivity: SHAP values add up correctly across features

    For linear models (Logistic Regression), SHAP = coefficient × feature_value
    This is exact and fast — no approximation needed.
    """

    def __init__(self, pipeline_path: str = None):
        self.pipeline  = None
        self.explainer = None
        self._load_pipeline(pipeline_path)

    def _load_pipeline(self, path: str = None):
        if path is None:
            # Default path from project structure
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            path = os.path.join(base, "ml", "models", "baseline_pipeline.pkl")

        if not os.path.exists(path):
            log.warning(f"Baseline pipeline not found: {path}. Run Phase 2 train.py first.")
            return

        with open(path, "rb") as f:
            self.pipeline = pickle.load(f)

        if _SHAP_AVAILABLE:
            clf = self.pipeline.named_steps["classifier"]
            # LinearExplainer works perfectly for Logistic Regression
            # It computes exact SHAP values using the model's coefficients
            self.explainer = shap.LinearExplainer(
                clf,
                masker=shap.maskers.Independent(
                    data=np.zeros((1, len(self.pipeline.named_steps["tfidf"].vocabulary_)))
                ),
            )
            log.info("SHAP LinearExplainer initialized.")

    def explain(self, text: str, n_top: int = 10) -> dict:
        """
        Compute SHAP values for a single text.

        Returns:
            dict with top FAKE words, top REAL words, and all word scores
        """
        if self.pipeline is None:
            return self._fallback_explanation(text)

        if not _SHAP_AVAILABLE:
            return self._fallback_explanation(text)

        try:
            from ml.baseline.preprocess_text import preprocess_text
            processed = preprocess_text(text)

            vec = self.pipeline.named_steps["tfidf"]
            clf = self.pipeline.named_steps["classifier"]

            # Transform text to TF-IDF vector
            X = vec.transform([processed])
            feature_names = np.array(vec.get_feature_names_out())

            # Get prediction probability
            if hasattr(clf, "predict_proba"):
                proba = clf.predict_proba(X)[0]
            else:
                proba = [0.5, 0.5]

            # Compute SHAP values
            shap_values = self.explainer.shap_values(X)

            # shap_values shape: (n_samples, n_features) or list of two for binary
            if isinstance(shap_values, list):
                # Take SHAP for class 0 (FAKE) — negative = pushes toward FAKE
                sv = shap_values[0][0]
            else:
                sv = shap_values[0]

            # Only look at features present in this text (non-zero TF-IDF)
            x_dense = X.toarray()[0]
            nonzero_idx = np.where(x_dense > 0)[0]

            word_scores = {}
            for idx in nonzero_idx:
                word  = feature_names[idx]
                score = float(sv[idx])
                if len(word) > 2:  # Skip very short tokens
                    word_scores[word] = round(score, 4)

            # Sort: most negative = strongest FAKE signal
            sorted_scores = sorted(word_scores.items(), key=lambda x: x[1])
            top_fake_words = [(w, abs(s)) for w, s in sorted_scores[:n_top] if s < 0]
            top_real_words = [(w, s) for w, s in reversed(sorted_scores) if s > 0][:n_top]

            return {
                "method":          "shap",
                "top_fake_words":  top_fake_words,
                "top_real_words":  top_real_words,
                "word_scores":     word_scores,
                "prediction_prob": {
                    "fake": round(float(proba[0]), 4),
                    "real": round(float(proba[1]), 4),
                },
                "explanation_text": self._build_explanation_text(top_fake_words, top_real_words, proba),
            }

        except Exception as e:
            log.error(f"SHAP explanation failed: {e}")
            return self._fallback_explanation(text)

    def _build_explanation_text(self, fake_words, real_words, proba) -> str:
        verdict = "FAKE" if proba[0] > 0.5 else "REAL"
        conf    = max(proba) * 100

        top_fake = ", ".join([f'"{w}"' for w, _ in fake_words[:3]])
        top_real = ", ".join([f'"{w}"' for w, _ in real_words[:3]])

        parts = [f"The model predicts this article is {verdict} with {conf:.1f}% confidence."]
        if top_fake:
            parts.append(f"Words suggesting FAKE news: {top_fake}.")
        if top_real:
            parts.append(f"Words suggesting REAL news: {top_real}.")
        parts.append("These words had the highest impact on the prediction (SHAP analysis).")
        return " ".join(parts)

    def _fallback_explanation(self, text: str) -> dict:
        """Return a structure with empty SHAP data when model unavailable."""
        return {
            "method": "fallback",
            "top_fake_words": [],
            "top_real_words": [],
            "word_scores": {},
            "prediction_prob": {"fake": 0.5, "real": 0.5},
            "explanation_text": "Explanation unavailable — model not loaded.",
        }


# =============================================================================
# LIME Explainer (model-agnostic — works on ANY model)
# =============================================================================

class LIMEExplainer:
    """
    LIME explanations for the fake news classifier.

    LIME ALGORITHM:
      1. Take the input text
      2. Generate N perturbed versions by randomly removing words
         "Biden signed the bill" → "Biden signed", "signed the bill", "Biden bill", ...
      3. Run the original model on all perturbed versions
      4. Fit a simple linear model on (perturbed_text → model_score) pairs
      5. The linear model's coefficients = word importance scores

    WHY LIME?
    • Works on ANY model (BERT, Logistic Regression, etc.)
    • Very intuitive — shows exactly which words matter
    • "Removing 'hoax' changes confidence from 87% to 42%"
    """

    def __init__(self, predict_fn=None):
        """
        Args:
            predict_fn: A function that takes a list of text strings
                        and returns an array of shape [n_samples, n_classes]
                        (probability distributions). Defaults to baseline model.
        """
        self.predict_fn = predict_fn
        self._explainer = None

        if _LIME_AVAILABLE:
            self._explainer = LimeTextExplainer(
                class_names=["FAKE", "REAL"],
                random_state=42,
            )

    def _get_default_predict_fn(self):
        """Load the baseline pipeline as the default prediction function."""
        try:
            base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            path = os.path.join(base, "ml", "models", "baseline_pipeline.pkl")

            with open(path, "rb") as f:
                pipeline = pickle.load(f)

            from ml.baseline.preprocess_text import preprocess_text

            def predict(texts):
                processed = [preprocess_text(t) for t in texts]
                clf = pipeline.named_steps["classifier"]
                vec = pipeline.named_steps["tfidf"]
                X   = vec.transform(processed)
                if hasattr(clf, "predict_proba"):
                    return clf.predict_proba(X)
                else:
                    preds = clf.predict(X)
                    probs = np.zeros((len(preds), 2))
                    for i, p in enumerate(preds):
                        probs[i, p] = 1.0
                    return probs

            return predict
        except Exception as e:
            log.warning(f"Could not load default predict_fn: {e}")
            return None

    def explain(self, text: str, n_features: int = 10, num_samples: int = 500) -> dict:
        """
        Compute LIME explanation for a single text.

        Args:
            text:        Raw news text
            n_features:  Number of top features to return
            num_samples: Number of perturbed samples (higher = more accurate but slower)

        Returns:
            dict with highlights for each word and explanation text
        """
        if not _LIME_AVAILABLE:
            return {"method": "lime_unavailable", "highlights": [], "explanation_text": "Install lime: pip install lime"}

        predict_fn = self.predict_fn or self._get_default_predict_fn()
        if predict_fn is None:
            return {"method": "lime_unavailable", "highlights": [], "explanation_text": "Model not available."}

        try:
            exp = self._explainer.explain_instance(
                text,
                predict_fn,
                num_features=n_features,
                num_samples=num_samples,
                labels=(0, 1),   # FAKE=0, REAL=1
            )

            # Extract word → score for FAKE class (class 0)
            # Positive score = word pushes toward FAKE
            # Negative score = word pushes away from FAKE (→ REAL)
            word_scores_fake = dict(exp.as_list(label=0))
            word_scores_real = dict(exp.as_list(label=1))

            # Build highlights for frontend rendering
            highlights = []
            for word, score in word_scores_fake.items():
                highlights.append({
                    "word":  word,
                    "score": round(score, 4),
                    "color": "red"   if score > 0.05 else
                             "green" if score < -0.05 else "gray",
                    "label": "FAKE indicator" if score > 0 else "REAL indicator",
                })

            # Sort by absolute value (most impactful first)
            highlights.sort(key=lambda h: abs(h["score"]), reverse=True)

            # Get prediction confidence
            proba    = predict_fn([text])[0]
            verdict  = "FAKE" if proba[0] > 0.5 else "REAL"
            conf     = max(proba) * 100

            # Top FAKE and REAL words
            top_fake = [(w, s) for w, s in word_scores_fake.items() if s > 0]
            top_real = [(w, abs(s)) for w, s in word_scores_fake.items() if s < 0]
            top_fake.sort(key=lambda x: x[1], reverse=True)
            top_real.sort(key=lambda x: x[1], reverse=True)

            explanation_text = (
                f"LIME analysis: Prediction is {verdict} ({conf:.1f}% confidence). "
                f"Words most indicative of FAKE: {', '.join(w for w,_ in top_fake[:3])}. "
                f"Words most indicative of REAL: {', '.join(w for w,_ in top_real[:3])}."
            )

            return {
                "method":           "lime",
                "highlights":       highlights[:n_features],
                "top_fake_words":   top_fake[:5],
                "top_real_words":   top_real[:5],
                "prediction_prob":  {"fake": round(float(proba[0]), 4), "real": round(float(proba[1]), 4)},
                "explanation_text": explanation_text,
            }

        except Exception as e:
            log.error(f"LIME explanation failed: {e}")
            return {"method": "lime_error", "highlights": [], "explanation_text": str(e)}


# =============================================================================
# Combined Explainer (exposes both SHAP and LIME through one interface)
# =============================================================================

class FakeNewsExplainer:
    """
    Unified explainer that provides both SHAP and LIME explanations.
    Called by Phase 7's POST /explain endpoint.
    """

    def __init__(self):
        self.shap_explainer = SHAPExplainer()
        self.lime_explainer = LIMEExplainer()
        log.info("FakeNewsExplainer initialized (SHAP + LIME).")

    def explain(self, text: str, method: str = "both") -> dict:
        """
        Generate explanation(s) for a text.

        Args:
            text:   Raw news text
            method: "shap" | "lime" | "both"

        Returns:
            Combined explanation dict ready for JSON serialization
        """
        result = {"text_preview": text[:200], "method": method}

        if method in ("shap", "both"):
            result["shap"] = self.shap_explainer.explain(text)

        if method in ("lime", "both"):
            result["lime"] = self.lime_explainer.explain(text)

        # Build a unified word importance dict (merge SHAP + LIME)
        if method == "both" and "shap" in result and "lime" in result:
            merged = {}
            for w, s in result["shap"].get("word_scores", {}).items():
                merged[w] = merged.get(w, 0) + s * 0.5
            for h in result["lime"].get("highlights", []):
                w = h["word"]
                merged[w] = merged.get(w, 0) + (-h["score"]) * 0.5  # LIME FAKE score is inverted
            result["merged_word_importance"] = {
                k: round(v, 4) for k, v in
                sorted(merged.items(), key=lambda x: abs(x[1]), reverse=True)[:20]
            }

        return result


# =============================================================================
# Singleton for Phase 7 API
# =============================================================================
_EXPLAINER: Optional[FakeNewsExplainer] = None

def get_explainer() -> FakeNewsExplainer:
    global _EXPLAINER
    if _EXPLAINER is None:
        _EXPLAINER = FakeNewsExplainer()
    return _EXPLAINER


# =============================================================================
# CLI Demo
# =============================================================================
if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    explainer = FakeNewsExplainer()

    texts = [
        "BOMBSHELL: Government EXPOSED for hiding the TRUTH about vaccines! "
        "Scientists have PROVEN that 5G towers cause cancer. Share before DELETED!",

        "The Federal Reserve raised interest rates by 25 basis points on Wednesday, "
        "citing continued inflation concerns. Markets reacted positively to the decision.",
    ]

    for text in texts:
        print(f"\n{'═'*60}")
        print(f"TEXT: {text[:100]}...")
        print(f"{'─'*60}")

        result = explainer.explain(text, method="shap")

        shap_data = result.get("shap", {})
        print(f"\nSHAP Top FAKE words: {shap_data.get('top_fake_words', [])[:5]}")
        print(f"SHAP Top REAL words: {shap_data.get('top_real_words', [])[:5]}")
        print(f"\nExplanation: {shap_data.get('explanation_text', '')}")
