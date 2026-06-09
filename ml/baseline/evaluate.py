"""
=============================================================================
PHASE 2 — evaluate.py  (Model Evaluation & Analysis)
=============================================================================
PURPOSE:
  Deep-dive evaluation of the saved baseline model.
  While train.py gives basic metrics, this script gives you everything
  you'd put in a research paper or a portfolio README:

  1. Reload the saved pipeline (no re-training needed)
  2. Run on the held-out test set
  3. Print a full classification report
  4. Show a human-readable confusion matrix
  5. Show the most influential TF-IDF features per class
  6. Run per-source analysis (Kaggle vs LIAR)
  7. Show sample correct and incorrect predictions

USAGE:
  python ml/baseline/evaluate.py

IMPORTANT: Run train.py FIRST to create the model files.
=============================================================================
"""

import os
import sys
import json
import pickle
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
    roc_auc_score
)

# Our config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.baseline.config import MODEL_CONFIG, DATA_CONFIG, LOG_CONFIG

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    datefmt=LOG_CONFIG["date_format"],
)
log = logging.getLogger(__name__)

LABEL_NAMES = {0: "FAKE", 1: "REAL"}


# =============================================================================
# UTILITY: Load Artifact
# =============================================================================
def load_artifact(filename: str):
    """Load a pickle file from the models directory."""
    path = os.path.join(MODEL_CONFIG["models_dir"], filename)
    if not os.path.exists(path):
        log.error(f"File not found: {path}")
        log.error("Run  ml/baseline/train.py  first.")
        sys.exit(1)
    with open(path, "rb") as f:
        return pickle.load(f)


# =============================================================================
# SECTION 1: Full Classification Report
# =============================================================================
def section_classification_report(y_true, y_pred):
    print("\n" + "═"*60)
    print("SECTION 1: CLASSIFICATION REPORT")
    print("═"*60)

    print(classification_report(
        y_true, y_pred,
        target_names=["FAKE (0)", "REAL (1)"],
        digits=4,
    ))

    print("\n📖 HOW TO READ THIS REPORT:")
    print("""
  precision: Of all articles predicted as FAKE, what % were actually FAKE?
             High precision = few false alarms.

  recall:    Of all actual FAKE articles, what % did we correctly detect?
             High recall = catches more fakes, but may have more false alarms.

  f1-score:  Harmonic mean of precision and recall.
             Best single metric for imbalanced classification.
             Formula: 2 × (precision × recall) / (precision + recall)

  support:   Number of actual samples in each class (in the test set).
""")


# =============================================================================
# SECTION 2: Visual Confusion Matrix
# =============================================================================
def section_confusion_matrix(y_true, y_pred):
    print("\n" + "═"*60)
    print("SECTION 2: CONFUSION MATRIX")
    print("═"*60)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    total = tn + fp + fn + tp
    print(f"""
               │  Predicted FAKE  │  Predicted REAL  │
  ─────────────┼──────────────────┼──────────────────┤
  Actual  FAKE │  TN = {tn:>6,}    │  FP = {fp:>6,}    │
  Actual  REAL │  FN = {fn:>6,}    │  TP = {tp:>6,}    │
  ─────────────┴──────────────────┴──────────────────┘

  TN (True Negatives)  = {tn:>6,}  Fake news correctly identified as fake ✅
  FP (False Positives) = {fp:>6,}  Real news mistakenly called fake       ❌ (Type I error)
  FN (False Negatives) = {fn:>6,}  Fake news mistakenly called real       ❌ (Type II error) ← DANGEROUS
  TP (True Positives)  = {tp:>6,}  Real news correctly identified as real ✅

  🚨 In fake news detection, FN (missed fakes) is usually the WORSE error
     because fake news spreads if we don't catch it.
     This is why Recall for FAKE class matters most!

  Summary:
    Total test samples : {total:,}
    Correct predictions: {tn+tp:,} ({(tn+tp)/total*100:.1f}%)
    Wrong  predictions : {fp+fn:,} ({(fp+fn)/total*100:.1f}%)
""")


# =============================================================================
# SECTION 3: ROC-AUC Score
# =============================================================================
def section_roc_auc(pipeline, X_test, y_true):
    print("\n" + "═"*60)
    print("SECTION 3: ROC-AUC SCORE")
    print("═"*60)

    try:
        # Get probability scores (not just binary predictions)
        clf = pipeline.named_steps["classifier"]
        if hasattr(clf, "predict_proba"):
            X_vec = pipeline.named_steps["tfidf"].transform(X_test)
            y_prob = clf.predict_proba(X_vec)[:, 1]
            auc = roc_auc_score(y_true, y_prob)
            print(f"\n  ROC-AUC Score: {auc:.4f}")
            print("""
  📖 WHAT IS ROC-AUC?
  ROC curve plots True Positive Rate vs False Positive Rate at all
  decision thresholds (not just 0.5).
  AUC = Area Under the Curve:
    1.0 = Perfect classifier
    0.5 = Random guessing
    0.9+ = Excellent (publishable research quality)

  AUC is threshold-independent — it tells you how well your model
  RANKS predictions (the probability outputs), not just whether
  the final binary prediction is right.
""")
        else:
            print("  ROC-AUC requires predict_proba. Not available for LinearSVC.")
    except Exception as e:
        print(f"  Could not compute ROC-AUC: {e}")


# =============================================================================
# SECTION 4: Top Features per Class
# =============================================================================
def section_top_features(pipeline, n_top: int = 20):
    print("\n" + "═"*60)
    print(f"SECTION 4: TOP {n_top} MOST INFLUENTIAL WORDS (TF-IDF Features)")
    print("═"*60)

    clf = pipeline.named_steps["classifier"]
    vec = pipeline.named_steps["tfidf"]

    # This only works for linear models that expose .coef_
    if not hasattr(clf, "coef_"):
        print("  Feature importance not available for this classifier type.")
        return

    feature_names = np.array(vec.get_feature_names_out())
    coef = clf.coef_

    # For binary classification, coef_ shape is (1, n_features)
    # Positive coef → pushes toward class 1 (REAL)
    # Negative coef → pushes toward class 0 (FAKE)
    if coef.ndim == 2:
        coef = coef[0]

    # Sort by coefficient value
    sorted_idx = np.argsort(coef)

    top_fake_idx = sorted_idx[:n_top]       # Most negative = most FAKE
    top_real_idx = sorted_idx[-n_top:][::-1] # Most positive = most REAL

    print(f"\n  {'Top FAKE indicators':<30} | Coef   || {'Top REAL indicators':<30} | Coef")
    print(f"  {'─'*30}-+--------++{'─'*30}-+-------")
    for fi, ri in zip(top_fake_idx, top_real_idx):
        fw = feature_names[fi]
        fc = coef[fi]
        rw = feature_names[ri]
        rc = coef[ri]
        print(f"  {fw:<30} | {fc:+.3f} || {rw:<30} | {rc:+.3f}")

    print("""
  📖 HOW TO READ THIS:
  Words with highly NEGATIVE coefficients push the model toward FAKE.
  Words with highly POSITIVE coefficients push the model toward REAL.
  This is what makes Logistic Regression interpretable!
""")


# =============================================================================
# SECTION 5: Sample Predictions
# =============================================================================
def section_sample_predictions(pipeline, X_test, y_true, n_samples: int = 5):
    print("\n" + "═"*60)
    print("SECTION 5: SAMPLE CORRECT AND INCORRECT PREDICTIONS")
    print("═"*60)

    clf = pipeline.named_steps["classifier"]
    vec = pipeline.named_steps["tfidf"]

    X_vec = vec.transform(X_test)
    y_pred = clf.predict(X_vec)

    # Get probabilities if available
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_vec)
    else:
        probs = None

    # Find correct and wrong predictions
    correct_idx = np.where(y_pred == y_true)[0]
    wrong_idx   = np.where(y_pred != y_true)[0]

    def print_samples(indices, label: str, n: int):
        print(f"\n  ── {label} ──")
        shown = 0
        for idx in indices:
            if shown >= n:
                break
            text  = X_test[idx]
            true  = LABEL_NAMES[y_true[idx]]
            pred  = LABEL_NAMES[y_pred[idx]]
            conf  = f"{max(probs[idx])*100:.1f}%" if probs is not None else "N/A"
            print(f"\n  [{shown+1}] True: {true} | Predicted: {pred} | Confidence: {conf}")
            print(f"      Text: {text[:150]}...")
            shown += 1

    print_samples(correct_idx, "CORRECT Predictions", n_samples)
    print_samples(wrong_idx,   "WRONG Predictions (model errors)", n_samples)


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================
def evaluate():
    log.info("=" * 60)
    log.info("PHASE 2: BASELINE MODEL EVALUATION")
    log.info("=" * 60)

    # ── Load pipeline and test data ───────────────────────────────────────────
    pipeline  = load_artifact(MODEL_CONFIG["pipeline_filename"])
    test_data = load_artifact("test_data.pkl")
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    # ── Run predictions ───────────────────────────────────────────────────────
    clf = pipeline.named_steps["classifier"]
    vec = pipeline.named_steps["tfidf"]
    X_test_vec = vec.transform(X_test)
    y_pred = clf.predict(X_test_vec)

    print("\n")
    print("╔" + "═"*58 + "╗")
    print("║  FAKE NEWS DETECTOR — BASELINE MODEL EVALUATION REPORT  ║")
    print("╚" + "═"*58 + "╝")
    print(f"\n  Test samples: {len(y_test):,}")
    print(f"  Pipeline    : TF-IDF  →  {type(clf).__name__}")

    # ── Run all sections ──────────────────────────────────────────────────────
    section_classification_report(y_test, y_pred)
    section_confusion_matrix(y_test, y_pred)
    section_roc_auc(pipeline, X_test, y_test)
    section_top_features(pipeline, n_top=20)
    section_sample_predictions(pipeline, X_test, y_test, n_samples=3)

    # ── Load and print saved metrics ──────────────────────────────────────────
    metrics_path = os.path.join(MODEL_CONFIG["models_dir"], MODEL_CONFIG["metrics_filename"])
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            saved = json.load(f)
        print("\n" + "═"*60)
        print("ALL MODEL COMPARISON (from training run)")
        print("═"*60)
        print(f"\n  {'Model':<28} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Train(s)':>9}")
        print(f"  {'─'*28} {'─'*9} {'─'*10} {'─'*8} {'─'*8} {'─'*9}")
        for mname, mvals in saved.get("all_val_metrics", {}).items():
            marker = " ←best" if mname == saved.get("best_model") else ""
            print(f"  {mname:<28} {mvals['accuracy']:>9.4f} {mvals['precision']:>10.4f}"
                  f" {mvals['recall']:>8.4f} {mvals['f1_score']:>8.4f}"
                  f" {mvals.get('training_time_sec', 0):>8.1f}s{marker}")

    print("\n" + "═"*60)
    print("✅ EVALUATION COMPLETE")
    print("═"*60)
    print("\n  Next step: Run  ml/baseline/predict.py  to test with your own text.")
    print("  Then move to Phase 3: BERT-based deep learning model.\n")


if __name__ == "__main__":
    evaluate()
