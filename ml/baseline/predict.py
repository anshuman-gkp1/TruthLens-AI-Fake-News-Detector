"""
=============================================================================
PHASE 2 — predict.py  (Single Prediction Inference Script)
=============================================================================
PURPOSE:
  Given any raw text (news article, headline, snippet), load the saved
  pipeline and return a prediction with confidence score.

  This is the foundation for Phase 7's API endpoint:
    POST /predict  →  calls predict_text()  →  returns JSON response

USAGE:
  # Interactive mode
  python ml/baseline/predict.py

  # Single text mode
  python ml/baseline/predict.py --text "Scientists discover new planet..."

  # File mode (predict from a .txt file)
  python ml/baseline/predict.py --file article.txt
=============================================================================
"""

import os
import sys
import pickle
import argparse
import logging

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.baseline.config          import MODEL_CONFIG, LOG_CONFIG
from ml.baseline.preprocess_text import preprocess_text

logging.basicConfig(level=logging.WARNING)  # Silent for inference
log = logging.getLogger(__name__)

LABEL_MAP = {0: "FAKE", 1: "REAL"}
EMOJI_MAP  = {0: "🔴", 1: "🟢"}


# =============================================================================
# Load Pipeline (once at module level — so repeated calls don't reload)
# =============================================================================
_PIPELINE = None

def get_pipeline():
    """
    Lazy-load the saved sklearn Pipeline.
    After the first call, returns the cached object.
    This pattern is used in production APIs to avoid reloading
    the model on every request.
    """
    global _PIPELINE
    if _PIPELINE is None:
        path = os.path.join(MODEL_CONFIG["models_dir"], MODEL_CONFIG["pipeline_filename"])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found at {path}. "
                "Please run  ml/baseline/train.py  first."
            )
        with open(path, "rb") as f:
            _PIPELINE = pickle.load(f)
    return _PIPELINE


# =============================================================================
# Core Prediction Function
# =============================================================================
def predict_text(raw_text: str) -> dict:
    """
    Run the full inference pipeline on a single raw text string.

    Pipeline steps (all happen inside this function):
      1. NLP preprocessing (tokenize, remove stopwords, lemmatize)
      2. TF-IDF transform (using the fitted vectorizer from training)
      3. Logistic Regression prediction (class label + probabilities)
      4. Build and return a result dictionary

    Args:
        raw_text: Any raw news text (article, headline, snippet)

    Returns:
        dict with keys:
          - label         : "FAKE" or "REAL"
          - label_id      : 0 or 1
          - confidence    : float  (e.g., 0.87 = 87% confidence)
          - prob_fake     : float  (probability of being fake)
          - prob_real     : float  (probability of being real)
          - text_preview  : first 100 chars of the processed text

    Example:
        predict_text("Scientists have cured cancer using a secret herb...")
        →  {"label": "FAKE", "confidence": 0.91, "prob_fake": 0.91, ...}
    """
    pipeline = get_pipeline()
    clf = pipeline.named_steps["classifier"]
    vec = pipeline.named_steps["tfidf"]

    # Step 1: NLP preprocessing
    processed = preprocess_text(raw_text)

    if not processed.strip():
        return {
            "label": "UNKNOWN",
            "label_id": -1,
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_real": 0.0,
            "text_preview": raw_text[:100],
            "error": "Text too short or empty after preprocessing."
        }

    # Step 2: TF-IDF vectorization (transform only — not fit!)
    X_vec = vec.transform([processed])

    # Step 3: Predict class label
    label_id = int(clf.predict(X_vec)[0])
    label    = LABEL_MAP[label_id]

    # Step 4: Get probabilities (if available)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_vec)[0]
        prob_fake = float(probs[0])
        prob_real = float(probs[1])
    elif hasattr(clf, "decision_function"):
        # LinearSVC doesn't have predict_proba — use decision function score
        # and convert to a pseudo-probability via sigmoid
        score = clf.decision_function(X_vec)[0]
        prob_real = float(1 / (1 + np.exp(-score)))  # sigmoid
        prob_fake = 1.0 - prob_real
    else:
        prob_fake = 1.0 if label_id == 0 else 0.0
        prob_real = 1.0 - prob_fake

    confidence = prob_fake if label_id == 0 else prob_real

    return {
        "label":        label,
        "label_id":     label_id,
        "confidence":   round(confidence, 4),
        "prob_fake":    round(prob_fake, 4),
        "prob_real":    round(prob_real, 4),
        "text_preview": processed[:100],
    }


# =============================================================================
# Pretty Print Result
# =============================================================================
def print_result(result: dict, raw_text: str):
    """Print a human-friendly prediction result to the terminal."""
    emoji = EMOJI_MAP.get(result.get("label_id", -1), "❓")
    label = result["label"]
    conf  = result["confidence"] * 100

    print("\n" + "─" * 60)
    print(f"  INPUT (first 100 chars):")
    print(f"  {raw_text[:100]}...")
    print(f"\n  VERDICT  : {emoji}  {label}")
    print(f"  Confidence : {conf:.1f}%")

    # Visual confidence bar
    bar_filled  = int(conf / 2)
    bar_empty   = 50 - bar_filled
    bar_color   = "🟥" * bar_filled if label == "FAKE" else "🟩" * bar_filled
    print(f"  [{'█' * bar_filled}{'░' * bar_empty}] {conf:.1f}%")

    print(f"\n  Probability breakdown:")
    print(f"    FAKE: {result['prob_fake']*100:.1f}%")
    print(f"    REAL: {result['prob_real']*100:.1f}%")
    print("─" * 60 + "\n")


# =============================================================================
# Example Texts for Demo
# =============================================================================
DEMO_TEXTS = [
    (
        "REAL",
        "The Federal Reserve raised interest rates by 25 basis points on Wednesday, "
        "as expected by markets, citing continued progress on inflation while acknowledging "
        "uncertainty about the economic outlook."
    ),
    (
        "FAKE",
        "BREAKING: Scientists CONFIRM that 5G towers are secretly controlling the weather! "
        "Government is HIDING this from you! Share before they DELETE this post!! "
        "The elites don't want you to know the TRUTH about what's happening to our skies."
    ),
    (
        "REAL",
        "NASA's James Webb Space Telescope has captured the deepest infrared image of the "
        "universe ever taken, showing thousands of galaxies including some of the faintest "
        "objects ever observed, the agency announced Tuesday."
    ),
    (
        "FAKE",
        "Local doctor EXPOSES the vaccine SCANDAL big pharma is hiding! "
        "This miracle herb cures all diseases and the government is banning it next month. "
        "Forward this to everyone you know before it's too late!!!"
    ),
]


# =============================================================================
# CLI Entry Point
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Predict whether a news article is FAKE or REAL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--text", type=str, help="News text to classify")
    parser.add_argument("--file", type=str, help="Path to .txt file containing news article")
    parser.add_argument("--demo", action="store_true", help="Run prediction on demo examples")
    args = parser.parse_args()

    if args.demo or (not args.text and not args.file):
        # Run demo examples
        print("\n" + "═"*60)
        print("BASELINE MODEL PREDICTION DEMO")
        print("═"*60)
        for expected, text in DEMO_TEXTS:
            result = predict_text(text)
            print_result(result, text)
            correct = "✅ CORRECT" if result["label"] == expected else "❌ WRONG"
            print(f"  Expected: {expected}  →  Got: {result['label']}  {correct}\n")

    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
        result = predict_text(text)
        print_result(result, text)

    elif args.text:
        result = predict_text(args.text)
        print_result(result, args.text)

    else:
        # Interactive mode
        print("\nFake News Detector — Interactive Mode")
        print("Type 'quit' to exit.\n")
        while True:
            text = input("Enter news text: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text:
                result = predict_text(text)
                print_result(result, text)


if __name__ == "__main__":
    main()
