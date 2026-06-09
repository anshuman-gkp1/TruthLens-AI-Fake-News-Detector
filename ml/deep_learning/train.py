"""
=============================================================================
PHASE 3 — train.py  (BERT Fine-Tuning Training Script)
=============================================================================
WHAT THIS SCRIPT DOES:
  1.  Load and split the preprocessed dataset
  2.  Load BERT tokenizer and model
  3.  Build PyTorch DataLoaders
  4.  Set up AdamW optimizer with linear warmup scheduler
  5.  Run the training loop (forward → loss → backward → update)
  6.  Evaluate on validation set after each epoch
  7.  Save the best model checkpoint
  8.  Log all metrics to JSON

KEY ML CONCEPTS EXPLAINED IN CODE:
  • Loss function (CrossEntropyLoss)
  • Backpropagation
  • AdamW optimizer
  • Learning rate scheduler (warmup + decay)
  • Gradient clipping
  • Mixed precision training (optional)
  • Early stopping

USAGE:
  python ml/deep_learning/train.py

  # Quick test on 2000 samples (much faster):
  Set DATA_CONFIG["max_samples"] = 2000 in config.py

ESTIMATED TIME:
  GPU (T4, e.g. Google Colab): ~15-20 min/epoch
  CPU only:                     ~60-120 min/epoch (use max_samples=2000!)

GOOGLE COLAB NOTE:
  If you have no GPU locally, copy this file to a Colab notebook.
  Colab gives you a free T4 GPU. Runtime → Change runtime → T4 GPU.
=============================================================================
"""

import os
import sys
import json
import time
import logging
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, classification_report
)

# Our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.deep_learning.config  import MODEL_CONFIG, TOKENIZER_CONFIG, TRAINING_CONFIG, DATA_CONFIG, PATHS, LOG_CONFIG
from ml.deep_learning.dataset import FakeNewsDataset, create_data_loaders, load_tokenizer
from ml.deep_learning.model   import FakeNewsClassifier, get_device

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    datefmt=LOG_CONFIG["date_format"],
)
log = logging.getLogger(__name__)

# ─── Reproducibility ─────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    """
    Set all random seeds for reproducibility.
    Without this, you'll get slightly different results each run.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(TRAINING_CONFIG["seed"])
os.makedirs(PATHS["models_dir"], exist_ok=True)
os.makedirs(PATHS["bert_model_dir"], exist_ok=True)


# =============================================================================
# STEP 1: Load and Split Dataset
# =============================================================================
def load_and_split():
    """Load merged_dataset.csv and split into train/val/test."""
    csv_path = DATA_CONFIG["processed_csv"]
    if not os.path.exists(csv_path):
        log.error(f"Dataset not found: {csv_path}")
        log.error("Run  data/preprocess.py  first.")
        sys.exit(1)

    log.info(f"Loading dataset: {csv_path}")
    df = pd.read_csv(csv_path).dropna(subset=["content", "label"])

    # Optional: limit samples for quick testing
    if DATA_CONFIG.get("max_samples"):
        n = DATA_CONFIG["max_samples"]
        log.warning(f"⚠️  LIMITING to {n:,} samples (for quick testing). Remove max_samples in config for full training.")
        df = df.sample(n=min(n, len(df)), random_state=DATA_CONFIG["random_seed"])

    X = df["content"].values
    y = df["label"].values.astype(int)

    log.info(f"Total samples: {len(X):,} | FAKE: {(y==0).sum():,} | REAL: {(y==1).sum():,}")

    seed = DATA_CONFIG["random_seed"]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    log.info(f"Split → Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# STEP 2: Evaluation Helper
# =============================================================================
@torch.no_grad()
def evaluate_epoch(model, data_loader, device) -> dict:
    """
    Evaluate the model on a DataLoader (no gradient computation).

    @torch.no_grad() decorator:
      Disables gradient tracking during evaluation.
      This saves memory (~2× less) and speeds up inference.
      We only need gradients during TRAINING (for backpropagation).

    Returns:
        dict with loss, accuracy, precision, recall, f1
    """
    model.eval()   # Put model in eval mode → disables dropout

    all_preds  = []
    all_labels = []
    total_loss = 0.0
    n_batches  = 0

    for batch in data_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        # Forward pass — model computes loss internally when labels are provided
        outputs = model(input_ids, attention_mask, labels=labels)
        loss    = outputs.loss
        logits  = outputs.logits

        total_loss += loss.item()
        n_batches  += 1

        # argmax gives the predicted class index
        preds = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / n_batches
    acc  = accuracy_score(all_labels, all_preds)
    f1   = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    prec = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="weighted", zero_division=0)

    return {
        "loss":      round(avg_loss, 4),
        "accuracy":  round(acc,  4),
        "f1":        round(f1,   4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
    }


# =============================================================================
# STEP 3: Training Loop
# =============================================================================
def train():
    """Main training function — orchestrates the entire fine-tuning process."""

    log.info("=" * 65)
    log.info("PHASE 3: BERT FINE-TUNING STARTED")
    log.info("=" * 65)

    device = get_device(preference="auto")

    # ── Load tokenizer & model ────────────────────────────────────────────────
    model_name = MODEL_CONFIG["model_name"]
    tokenizer  = load_tokenizer(model_name)
    model      = FakeNewsClassifier(model_name, num_labels=MODEL_CONFIG["num_labels"])
    model.to(device)

    # ── Load data ─────────────────────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()

    train_loader, val_loader, test_loader = create_data_loaders(
        X_train, y_train,
        X_val,   y_val,
        X_test,  y_test,
        tokenizer=tokenizer,
        batch_size=TRAINING_CONFIG["batch_size"],
        max_length=TOKENIZER_CONFIG["max_length"],
        num_workers=0,   # 0 = safe on Windows (avoids multiprocessing issues)
    )

    # ── Optimizer ─────────────────────────────────────────────────────────────
    # WHY AdamW (not Adam)?
    # AdamW = Adam + Weight Decay (L2 regularization applied correctly).
    # Regular Adam applies weight decay incorrectly in the update step.
    # The BERT paper and almost all Transformer fine-tuning uses AdamW.
    #
    # We use two parameter groups:
    #   Group 1: All BERT params EXCEPT biases/LayerNorm → apply weight decay
    #   Group 2: Biases and LayerNorm params → NO weight decay
    #            (regularizing biases and layer norms hurts convergence)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_params = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": TRAINING_CONFIG["weight_decay"],
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_params, lr=TRAINING_CONFIG["learning_rate"])

    # ── Learning Rate Scheduler ───────────────────────────────────────────────
    # WHY a scheduler?
    # Constant LR for BERT fine-tuning leads to unstable training.
    # We use linear warmup + linear decay:
    #
    #   Epoch 1 first 10%:  LR ramps from 0 → 2e-5   (warmup)
    #   Remaining steps:    LR decays  2e-5 → 0       (linear decay)
    #
    # Warmup prevents large updates at the start that could destroy
    # BERT's pre-trained weights.

    num_epochs  = TRAINING_CONFIG["num_epochs"]
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * TRAINING_CONFIG["warmup_ratio"])

    log.info(f"Total training steps : {total_steps:,}")
    log.info(f"Warmup steps         : {warmup_steps:,}")

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training variables ────────────────────────────────────────────────────
    best_val_f1    = 0.0
    training_log   = []
    global_step    = 0

    log.info("\n" + "─" * 65)
    log.info(f"Starting training for {num_epochs} epoch(s)...")
    log.info("─" * 65)

    for epoch in range(1, num_epochs + 1):
        model.train()   # Set model to training mode (enables dropout)
        epoch_loss = 0.0
        epoch_start = time.time()

        log.info(f"\n📚 Epoch {epoch}/{num_epochs}")

        for step, batch in enumerate(train_loader, 1):
            # ── Move batch to device (GPU if available) ────────────────────
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            # ── Forward pass ───────────────────────────────────────────────
            # The model computes CrossEntropyLoss internally when labels provided
            outputs = model(input_ids, attention_mask, labels=labels)
            loss    = outputs.loss

            # ── Backward pass (Backpropagation) ────────────────────────────
            # loss.backward() computes gradients for ALL parameters
            # using the chain rule of calculus.
            # Gradient = "which direction should each weight move to reduce loss?"
            loss.backward()

            # ── Gradient Clipping ──────────────────────────────────────────
            # Clips all gradients to have max L2 norm of max_grad_norm.
            # Prevents "exploding gradients" — a common issue in deep networks.
            # Without this, one bad batch can cause the optimizer to take a
            # catastrophically large step and destroy the model weights.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                TRAINING_CONFIG["max_grad_norm"]
            )

            # ── Optimizer step: Update weights ─────────────────────────────
            optimizer.step()

            # ── Scheduler step: Update learning rate ───────────────────────
            scheduler.step()

            # ── Zero gradients ─────────────────────────────────────────────
            # IMPORTANT: PyTorch accumulates gradients by default.
            # We must zero them out before the next forward pass,
            # otherwise gradients from previous batches accumulate.
            optimizer.zero_grad()

            epoch_loss  += loss.item()
            global_step += 1

            # Log progress every 50 steps
            if step % 50 == 0:
                avg = epoch_loss / step
                lr  = scheduler.get_last_lr()[0]
                log.info(f"  Step {step:>4}/{len(train_loader)} | Loss: {avg:.4f} | LR: {lr:.2e}")

        # ── Epoch summary ─────────────────────────────────────────────────────
        elapsed   = time.time() - epoch_start
        avg_loss  = epoch_loss / len(train_loader)

        # ── Validate ──────────────────────────────────────────────────────────
        log.info(f"  Running validation...")
        val_metrics = evaluate_epoch(model, val_loader, device)

        log.info(f"\n  ┌─── EPOCH {epoch} RESULTS ─────────────────────────────┐")
        log.info(f"  │ Train Loss: {avg_loss:.4f}  |  Time: {elapsed:.0f}s          │")
        log.info(f"  │ Val Loss:   {val_metrics['loss']:.4f}                          │")
        log.info(f"  │ Val Acc:    {val_metrics['accuracy']:.4f}  ({val_metrics['accuracy']*100:.2f}%)        │")
        log.info(f"  │ Val F1:     {val_metrics['f1']:.4f}                           │")
        log.info(f"  └───────────────────────────────────────────────────────┘")

        # ── Save best model ───────────────────────────────────────────────────
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            model.save(PATHS["bert_model_dir"])
            tokenizer.save_pretrained(PATHS["bert_model_dir"])
            log.info(f"  🏆 New best model saved! Val F1: {best_val_f1:.4f}")

        # Log epoch data
        training_log.append({
            "epoch":      epoch,
            "train_loss": round(avg_loss, 4),
            "val":        val_metrics,
            "elapsed_sec": round(elapsed, 1),
        })

    # ── Final Test Set Evaluation ─────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("FINAL EVALUATION ON HELD-OUT TEST SET")
    log.info("(Loading best saved model checkpoint...)")
    log.info("=" * 65)

    # Load best model checkpoint
    best_model = FakeNewsClassifier.load(PATHS["bert_model_dir"])
    best_model.to(device)

    test_metrics = evaluate_epoch(best_model, test_loader, device)

    log.info(f"\n  Test Accuracy : {test_metrics['accuracy']:.4f}  ({test_metrics['accuracy']*100:.2f}%)")
    log.info(f"  Test F1       : {test_metrics['f1']:.4f}")
    log.info(f"  Test Precision: {test_metrics['precision']:.4f}")
    log.info(f"  Test Recall   : {test_metrics['recall']:.4f}")

    # ── Save all metrics to JSON ──────────────────────────────────────────────
    output = {
        "model_name":      MODEL_CONFIG["model_name"],
        "best_val_f1":     best_val_f1,
        "test_metrics":    test_metrics,
        "training_log":    training_log,
        "hyperparameters": {
            "batch_size":    TRAINING_CONFIG["batch_size"],
            "num_epochs":    num_epochs,
            "learning_rate": TRAINING_CONFIG["learning_rate"],
            "max_length":    TOKENIZER_CONFIG["max_length"],
        },
    }
    with open(PATHS["metrics_file"], "w") as f:
        json.dump(output, f, indent=2)
    log.info(f"\n  💾 Metrics saved: {PATHS['metrics_file']}")

    # ── Save test data for evaluate.py ───────────────────────────────────────
    import pickle
    test_data_path = os.path.join(PATHS["models_dir"], "bert_test_data.pkl")
    with open(test_data_path, "wb") as f:
        pickle.dump({"X_test": X_test, "y_test": y_test}, f)
    log.info(f"  💾 Test data saved: {test_data_path}")

    log.info("\n" + "=" * 65)
    log.info("✅ BERT TRAINING COMPLETE")
    log.info("=" * 65)
    log.info(f"\n  Best Val F1  : {best_val_f1:.4f}")
    log.info(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
    log.info(f"  Test F1      : {test_metrics['f1']:.4f}")
    log.info(f"\n  Model saved to : {PATHS['bert_model_dir']}")
    log.info(f"  Next step      : python ml/deep_learning/evaluate.py")

    return test_metrics


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":
    train()
