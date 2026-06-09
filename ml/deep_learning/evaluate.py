"""
=============================================================================
PHASE 3 — evaluate.py  (BERT Model Evaluation + Baseline Comparison)
=============================================================================
PURPOSE:
  Deep evaluation of the fine-tuned BERT model AND direct comparison
  with the Phase 2 baseline (TF-IDF + Logistic Regression).

WHAT THIS SHOWS:
  1. BERT's full classification report on the test set
  2. Confusion matrix analysis
  3. Side-by-side comparison: BERT vs Baseline
  4. Error analysis — what types of articles trip up BERT?
  5. Confidence distribution — is BERT well-calibrated?

USAGE:
  python ml/deep_learning/evaluate.py
=============================================================================
"""

import os
import sys
import json
import pickle
import logging

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, classification_report, confusion_matrix, roc_auc_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.deep_learning.config  import MODEL_CONFIG, TOKENIZER_CONFIG, TRAINING_CONFIG, PATHS, LOG_CONFIG
from ml.deep_learning.dataset import FakeNewsDataset, load_tokenizer
from ml.deep_learning.model   import FakeNewsClassifier, get_device
from torch.utils.data         import DataLoader

logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    datefmt=LOG_CONFIG["date_format"],
)
log = logging.getLogger(__name__)


# =============================================================================
# Load BERT model and run predictions on test set
# =============================================================================
@torch.no_grad()
def get_bert_predictions(model, tokenizer, X_test, y_test, device, batch_size=32):
    """
    Run the fine-tuned BERT model on the test set and collect all predictions
    and probability scores.

    Returns:
        y_pred  : numpy array of predicted class labels
        y_proba : numpy array of shape [n, 2] (prob fake, prob real)
    """
    model.eval()

    dataset = FakeNewsDataset(
        X_test, y_test, tokenizer, max_length=TOKENIZER_CONFIG["max_length"]
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds  = []
    all_probs  = []

    log.info(f"Running inference on {len(X_test):,} test samples...")

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(input_ids, attention_mask)
        logits  = outputs.logits

        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_probs)


# =============================================================================
# Section helpers
# =============================================================================
def section_header(title: str):
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print(f"{'═'*65}")


def print_bert_report(y_true, y_pred, y_proba):
    section_header("BERT CLASSIFICATION REPORT")

    print(classification_report(
        y_true, y_pred,
        target_names=["FAKE (0)", "REAL (1)"],
        digits=4,
    ))

    # ROC-AUC
    auc = roc_auc_score(y_true, y_proba[:, 1])
    print(f"  ROC-AUC Score: {auc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total = len(y_true)
    print(f"""
  Confusion Matrix:
               │  Pred FAKE  │  Pred REAL  │
  ─────────────┼─────────────┼─────────────┤
  True  FAKE   │  TN={tn:>6,}  │  FP={fp:>6,}  │
  True  REAL   │  FN={fn:>6,}  │  TP={tp:>6,}  │

  Accuracy : {(tn+tp)/total*100:.2f}%
  FP Rate  : {fp/(fp+tn)*100:.2f}%  (real articles wrongly flagged as fake)
  FN Rate  : {fn/(fn+tp)*100:.2f}%  (fake articles that slipped through — DANGEROUS)
""")


def print_comparison(bert_metrics: dict, baseline_metrics_path: str):
    """
    Compare BERT against the Phase 2 baseline side by side.
    """
    section_header("BERT vs BASELINE COMPARISON")

    # Load baseline metrics
    if not os.path.exists(baseline_metrics_path):
        print("  ⚠️  Baseline metrics not found. Run Phase 2 train.py first.")
        return

    with open(baseline_metrics_path) as f:
        baseline = json.load(f)

    b_test = baseline.get("test_metrics", {})
    best_m = baseline.get("best_model", "Logistic Regression")

    print(f"""
  {'Metric':<22} {'Baseline ('+best_m[:12]+')':<22} {'BERT (Fine-tuned)':<22} {'Winner':<10}
  {'─'*22} {'─'*22} {'─'*22} {'─'*10}""")

    metrics_to_compare = [
        ("Accuracy",  "accuracy"),
        ("Precision", "precision"),
        ("Recall",    "recall"),
        ("F1 Score",  "f1_score"),
    ]

    for label, key in metrics_to_compare:
        b_val = b_test.get(key, 0.0)
        bert_val = bert_metrics.get(key, 0.0)
        winner = "🤖 BERT" if bert_val > b_val else "📊 Baseline"
        diff = abs(bert_val - b_val) * 100
        print(f"  {label:<22} {b_val:<22.4f} {bert_val:<22.4f} {winner}  (+{diff:.2f}%)")

    print("""
  WHY BERT IS (USUALLY) BETTER:
  ─────────────────────────────
  1. Contextual embeddings: BERT understands "bank account" vs "river bank"
     TF-IDF treats them identically (same token "bank")

  2. Pre-training knowledge: BERT has "read" Wikipedia and books.
     It already knows which entities, facts, and phrases are real.

  3. Attention mechanism: BERT can capture long-range dependencies.
     "The senator from New York, who previously denied involvement, said..."
     BERT connects "senator" to "denied" across many words.
     TF-IDF only counts word frequencies, losing all order information.

  WHY BASELINE IS STILL USEFUL:
  ──────────────────────────────
  • 100× faster inference (critical for real-time APIs)
  • 1000× smaller model file (no 440MB download)
  • More interpretable (you can inspect TF-IDF weights)
  • Works on CPU in milliseconds
  → In our final system, we use BOTH and ensemble their scores.
""")


def print_confidence_analysis(y_true, y_pred, y_proba):
    """Analyze how confident BERT is and whether it's well-calibrated."""
    section_header("CONFIDENCE ANALYSIS")

    confidences = np.max(y_proba, axis=1)  # Max probability = confidence
    correct_mask = (y_pred == y_true)

    conf_correct = confidences[correct_mask]
    conf_wrong   = confidences[~correct_mask]

    print(f"""
  Confidence on CORRECT predictions:
    Mean:   {conf_correct.mean():.4f} ({conf_correct.mean()*100:.1f}%)
    Median: {np.median(conf_correct):.4f}
    % with >90% confidence: {(conf_correct > 0.9).mean()*100:.1f}%

  Confidence on WRONG predictions:
    Mean:   {conf_wrong.mean():.4f} ({conf_wrong.mean()*100:.1f}%)
    Median: {np.median(conf_wrong):.4f}
    % with >90% confidence (overconfident errors!): {(conf_wrong > 0.9).mean()*100:.1f}%

  📊 INTERPRETATION:
    • High confidence on correct → good calibration ✅
    • Low confidence on wrong → model "knows what it doesn't know" ✅
    • High confidence on wrong → OVERCONFIDENT — dangerous in production ❌
    → We use confidence scores in Phase 7 API responses.
""")


def print_error_analysis(X_test, y_true, y_pred, y_proba, n: int = 5):
    """Show examples of BERT's mistakes."""
    section_header(f"ERROR ANALYSIS — {n} Most Confident Wrong Predictions")

    wrong_idx       = np.where(y_pred != y_true)[0]
    wrong_conf      = np.max(y_proba[wrong_idx], axis=1)
    sorted_wrong    = wrong_idx[np.argsort(-wrong_conf)]  # Most confident errors first

    labels = {0: "FAKE", 1: "REAL"}

    for i, idx in enumerate(sorted_wrong[:n]):
        true_label = labels[y_true[idx]]
        pred_label = labels[y_pred[idx]]
        confidence = np.max(y_proba[idx]) * 100
        text       = str(X_test[idx])[:200]

        print(f"""
  [{i+1}] True: {true_label} | Predicted: {pred_label} | Confidence: {confidence:.1f}%
      "{text}..."
""")


# =============================================================================
# Main
# =============================================================================
def evaluate():
    log.info("=" * 65)
    log.info("PHASE 3: BERT MODEL EVALUATION")
    log.info("=" * 65)

    # Check model exists
    if not os.path.exists(PATHS["bert_model_dir"]):
        log.error(f"Fine-tuned model not found: {PATHS['bert_model_dir']}")
        log.error("Run  ml/deep_learning/train.py  first.")
        sys.exit(1)

    device    = get_device("auto")
    model     = FakeNewsClassifier.load(PATHS["bert_model_dir"])
    model.to(device)
    tokenizer = load_tokenizer(PATHS["bert_model_dir"])

    # Load test data
    test_data_path = os.path.join(PATHS["models_dir"], "bert_test_data.pkl")
    if not os.path.exists(test_data_path):
        log.error("Test data not found. Run train.py first.")
        sys.exit(1)

    with open(test_data_path, "rb") as f:
        test_data = pickle.load(f)
    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    # Run predictions
    y_pred, y_proba = get_bert_predictions(model, tokenizer, X_test, y_test, device)

    # Compute metrics
    bert_metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
    }

    # Print all sections
    print_bert_report(y_test, y_pred, y_proba)

    baseline_path = os.path.join(PATHS["models_dir"], "baseline_metrics.json")
    print_comparison(bert_metrics, baseline_path)

    print_confidence_analysis(y_test, y_pred, y_proba)
    print_error_analysis(X_test, y_test, y_pred, y_proba, n=3)

    print(f"\n{'═'*65}")
    print("✅ EVALUATION COMPLETE")
    print(f"{'═'*65}")
    print(f"\n  BERT Test F1: {bert_metrics['f1_score']:.4f}")
    print(f"  Next step   : python ml/deep_learning/predict.py --demo")
    print(f"  Then move to: Phase 4 — Fact Verification Engine\n")


if __name__ == "__main__":
    evaluate()
