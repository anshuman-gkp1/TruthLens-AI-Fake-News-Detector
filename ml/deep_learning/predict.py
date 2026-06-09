"""
=============================================================================
PHASE 3 — predict.py  (BERT Inference Pipeline)
=============================================================================
PURPOSE:
  Production-ready inference wrapper for the fine-tuned BERT model.
  The predict_bert() function here will be called by Phase 7's FastAPI
  endpoint: POST /predict

  This script also runs a side-by-side comparison:
    Baseline (TF-IDF + LR) vs BERT on the same input.

USAGE:
  python ml/deep_learning/predict.py --demo
  python ml/deep_learning/predict.py --text "Your news text here"
  python ml/deep_learning/predict.py          (interactive mode)
=============================================================================
"""

import os
import sys
import time
import pickle
import argparse
import logging

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.deep_learning.config  import MODEL_CONFIG, TOKENIZER_CONFIG, PATHS
from ml.deep_learning.dataset import load_tokenizer
from ml.deep_learning.model   import FakeNewsClassifier, get_device

logging.basicConfig(level=logging.WARNING)

LABEL_MAP = {0: "FAKE", 1: "REAL"}
EMOJI_MAP  = {0: "🔴", 1: "🟢"}

# ─── Singletons (loaded once, reused on every call) ───────────────────────────
_BERT_MODEL     = None
_BERT_TOKENIZER = None
_DEVICE         = None


def _load_bert():
    """Lazy-load the fine-tuned BERT model on first call."""
    global _BERT_MODEL, _BERT_TOKENIZER, _DEVICE

    if _BERT_MODEL is None:
        if not os.path.exists(PATHS["bert_model_dir"]):
            raise FileNotFoundError(
                f"BERT model not found at {PATHS['bert_model_dir']}.\n"
                "Run  ml/deep_learning/train.py  first."
            )
        _DEVICE         = get_device("auto")
        _BERT_MODEL     = FakeNewsClassifier.load(PATHS["bert_model_dir"])
        _BERT_MODEL.to(_DEVICE)
        _BERT_MODEL.eval()
        _BERT_TOKENIZER = load_tokenizer(PATHS["bert_model_dir"])

    return _BERT_MODEL, _BERT_TOKENIZER, _DEVICE


# =============================================================================
# Core BERT Prediction Function
# =============================================================================
@torch.no_grad()
def predict_bert(raw_text: str) -> dict:
    """
    Run BERT inference on a single raw text string.

    INFERENCE PIPELINE:
      1. Tokenize text → input_ids, attention_mask
      2. Forward pass through BERT (no gradients)
      3. Softmax → probabilities
      4. argmax → predicted class

    @torch.no_grad():
      Disables gradient computation (saves memory, speeds up inference).
      We ONLY need gradients during training (for backpropagation).
      During inference we're just doing a forward pass.

    Args:
        raw_text: Any raw news article text string

    Returns:
        dict with: label, label_id, confidence, prob_fake, prob_real,
                   inference_time_ms
    """
    model, tokenizer, device = _load_bert()
    start_time = time.time()

    # Tokenize
    encoding = tokenizer(
        raw_text,
        max_length=TOKENIZER_CONFIG["max_length"],
        truncation=True,
        padding="max_length",
        return_tensors="pt",
        return_attention_mask=True,
        return_token_type_ids=False,
    )

    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    # Forward pass
    outputs = model(input_ids, attention_mask)
    logits  = outputs.logits

    # Softmax → probabilities
    probs    = torch.softmax(logits, dim=-1)[0]
    label_id = int(torch.argmax(probs).item())
    label    = LABEL_MAP[label_id]

    prob_fake = float(probs[0].item())
    prob_real = float(probs[1].item())
    confidence = prob_fake if label_id == 0 else prob_real

    elapsed_ms = (time.time() - start_time) * 1000

    return {
        "label":             label,
        "label_id":          label_id,
        "confidence":        round(confidence, 4),
        "prob_fake":         round(prob_fake, 4),
        "prob_real":         round(prob_real, 4),
        "inference_time_ms": round(elapsed_ms, 1),
        "model":             "bert-finetuned",
    }


# =============================================================================
# Baseline comparison helper
# =============================================================================
def predict_baseline(raw_text: str) -> dict:
    """Load and run the Phase 2 baseline pipeline for comparison."""
    try:
        baseline_path = os.path.join(
            os.path.dirname(PATHS["models_dir"]),
            "models", "baseline_pipeline.pkl"
        )
        # Adjusted path
        baseline_path = os.path.join(PATHS["models_dir"], "baseline_pipeline.pkl")
        if not os.path.exists(baseline_path):
            return {"label": "N/A", "confidence": 0.0, "error": "Baseline model not found"}

        with open(baseline_path, "rb") as f:
            pipeline = pickle.load(f)

        # Import baseline preprocessing
        from ml.baseline.preprocess_text import preprocess_text
        processed = preprocess_text(raw_text)

        start = time.time()
        clf = pipeline.named_steps["classifier"]
        vec = pipeline.named_steps["tfidf"]
        X_vec = vec.transform([processed])
        label_id = int(clf.predict(X_vec)[0])
        elapsed_ms = (time.time() - start) * 1000

        if hasattr(clf, "predict_proba"):
            probs    = clf.predict_proba(X_vec)[0]
            prob_f   = float(probs[0])
            prob_r   = float(probs[1])
        else:
            prob_f = 1.0 if label_id == 0 else 0.0
            prob_r = 1.0 - prob_f

        confidence = prob_f if label_id == 0 else prob_r
        return {
            "label":             LABEL_MAP[label_id],
            "label_id":          label_id,
            "confidence":        round(confidence, 4),
            "inference_time_ms": round(elapsed_ms, 1),
            "model":             "tfidf-logreg",
        }
    except Exception as e:
        return {"label": "ERROR", "confidence": 0.0, "error": str(e)}


# =============================================================================
# Pretty print
# =============================================================================
def print_comparison(text: str, bert_result: dict, baseline_result: dict):
    """Print a formatted side-by-side comparison of BERT vs Baseline."""
    print("\n" + "─" * 65)
    print(f"  TEXT: {text[:100]}...")
    print("─" * 65)

    b_label = baseline_result.get("label", "N/A")
    bert_label = bert_result["label"]

    # Determine agreement
    agreement = "✅ AGREE" if b_label == bert_label else "⚠️  DISAGREE"
    print(f"  Models {agreement}")
    print()

    row = f"  {'Model':<25} {'Verdict':<10} {'Confidence':<14} {'Time':<10}"
    print(row)
    print(f"  {'─'*25} {'─'*10} {'─'*14} {'─'*10}")

    emoji_bert = EMOJI_MAP.get(bert_result.get("label_id", -1), "❓")
    emoji_base = EMOJI_MAP.get(baseline_result.get("label_id", -1), "❓")

    print(f"  {'BERT (fine-tuned)':<25} {emoji_bert} {bert_label:<8} "
          f"{bert_result['confidence']*100:<13.1f}% {bert_result.get('inference_time_ms', 0):.0f}ms")
    print(f"  {'Baseline (TF-IDF+LR)':<25} {emoji_base} {b_label:<8} "
          f"{baseline_result.get('confidence', 0)*100:<13.1f}% {baseline_result.get('inference_time_ms', 0):.0f}ms")

    print("─" * 65 + "\n")


# =============================================================================
# Demo texts
# =============================================================================
DEMO_TEXTS = [
    (
        "REAL",
        "The Federal Reserve held interest rates steady on Wednesday, as widely expected, "
        "but signaled that borrowing costs will remain elevated for longer than markets anticipated."
    ),
    (
        "FAKE",
        "URGENT: Government to begin mandatory microchip implants next month! "
        "Scientists confirm chips will be used for mind control and tracking. "
        "Share this immediately before they shut this page down!!!"
    ),
    (
        "REAL",
        "Apple unveiled its latest MacBook Pro lineup featuring the M3 chip series, "
        "claiming up to 60 percent faster performance compared to the previous generation."
    ),
    (
        "FAKE",
        "Local man discovers ancient herbal remedy BANNED by the FDA that cures diabetes, "
        "cancer and heart disease in 3 days. Big pharma is furious. Watch before removed."
    ),
]


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="BERT Fake News Prediction")
    parser.add_argument("--text", type=str,  help="Text to classify")
    parser.add_argument("--demo", action="store_true", help="Run demo examples")
    args = parser.parse_args()

    print("\n" + "═"*65)
    print("  FAKE NEWS DETECTOR — BERT INFERENCE")
    print("  Loading model (may take 10-30 seconds)...")
    print("═"*65)

    if args.demo or not args.text:
        for expected, text in DEMO_TEXTS:
            bert_result     = predict_bert(text)
            baseline_result = predict_baseline(text)
            print_comparison(text, bert_result, baseline_result)

            correct = "✅ CORRECT" if bert_result["label"] == expected else "❌ WRONG"
            print(f"  Expected: {expected}  →  BERT: {bert_result['label']}  {correct}\n")

    elif args.text:
        bert_result     = predict_bert(args.text)
        baseline_result = predict_baseline(args.text)
        print_comparison(args.text, bert_result, baseline_result)

    else:
        print("Interactive mode — type 'quit' to exit\n")
        while True:
            text = input("Enter news text: ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if text:
                bert_result     = predict_bert(text)
                baseline_result = predict_baseline(text)
                print_comparison(text, bert_result, baseline_result)


if __name__ == "__main__":
    main()
