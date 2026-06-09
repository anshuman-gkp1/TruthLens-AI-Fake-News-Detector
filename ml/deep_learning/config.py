"""
=============================================================================
PHASE 3 — config.py  (BERT / Deep Learning Configuration)
=============================================================================
All BERT fine-tuning hyperparameters live here.
Change ONE value here → it propagates to train.py, evaluate.py, predict.py.

KEY CONCEPT: Why do we "fine-tune" BERT instead of training from scratch?
─────────────────────────────────────────────────────────────────────────
BERT was pre-trained by Google on:
  • BookCorpus  (800M words of books)
  • Wikipedia   (2.5B words)

That pre-training took months on 64 TPU chips. It learned rich
representations of English — grammar, facts, relationships between concepts.

Fine-tuning means:
  1. Take BERT's already-learned weights (its "knowledge")
  2. Add a small classification head on top (2 output neurons: FAKE / REAL)
  3. Train the WHOLE network (BERT + head) on our fake news data
     with a VERY small learning rate (2e-5 vs typical 1e-3)
  4. BERT adjusts its weights slightly to specialise for our task
     while keeping the general language understanding it already has.

This is called Transfer Learning — one of the most powerful ideas in modern AI.
=============================================================================
"""

import os

# ─── Resolve project root ─────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))   # ml/deep_learning/
_ML_DIR      = os.path.dirname(_THIS_DIR)                    # ml/
PROJECT_ROOT = os.path.dirname(_ML_DIR)                      # fake-news-detector/

# ─── Model selection ──────────────────────────────────────────────────────────
MODEL_CONFIG = {
    # The pre-trained model to download from HuggingFace Hub.
    # "bert-base-uncased": 12-layer BERT, ~110M parameters.
    #   "uncased" = all text lowercased before tokenization.
    #   "base"    = smaller/faster version vs "bert-large-uncased" (340M params)
    #
    # Alternatives to try (just change this string):
    #   "distilbert-base-uncased"    → 40% faster, 60% smaller, 97% of BERT's accuracy
    #   "roberta-base"               → Often beats BERT on fine-tuning tasks
    #   "albert-base-v2"             → Even smaller, good for low-memory machines
    "model_name": "bert-base-uncased",

    # Number of output classes: 0 = FAKE, 1 = REAL
    "num_labels": 2,

    # Label mapping for human-readable output
    "id2label": {0: "FAKE", 1: "REAL"},
    "label2id": {"FAKE": 0, "REAL": 1},
}

# ─── Tokenizer configuration ──────────────────────────────────────────────────
TOKENIZER_CONFIG = {
    # max_length: BERT can only handle sequences of ≤ 512 tokens.
    # Most news articles are longer, so we truncate.
    # 256 is a good balance: covers most headlines+summaries, trains 2× faster than 512.
    "max_length": 256,

    # truncation: If text is longer than max_length, cut the end off.
    "truncation": True,

    # padding: Pad shorter texts to max_length with [PAD] tokens.
    # "max_length" pads ALL sequences to exactly 256 tokens.
    "padding": "max_length",

    # return_tensors: Return PyTorch tensors (not Python lists)
    "return_tensors": "pt",
}

# ─── Training hyperparameters ─────────────────────────────────────────────────
TRAINING_CONFIG = {
    # batch_size: How many samples to process simultaneously on GPU/CPU.
    # Larger batch = faster training but more memory.
    # 16 is safe for most 8GB GPU or 16GB RAM machines.
    # Lower to 8 if you get CUDA Out Of Memory errors.
    "batch_size": 16,

    # num_epochs: How many times to iterate through the full training data.
    # BERT fine-tuning typically needs only 3-5 epochs.
    # More epochs → overfitting risk.
    "num_epochs": 3,

    # learning_rate: How fast to update weights during backpropagation.
    # 2e-5 is the "golden rule" for BERT fine-tuning — any higher and
    # you risk "catastrophic forgetting" (destroying BERT's pre-trained knowledge).
    "learning_rate": 2e-5,

    # weight_decay: L2 regularization to prevent overfitting.
    # Applied to all weights except biases and LayerNorm parameters.
    "weight_decay": 0.01,

    # warmup_steps: Learning rate linearly increases from 0 to learning_rate
    # over the first N steps, then linearly decays.
    # This "warm-up" prevents large gradient updates at the start of training.
    "warmup_ratio": 0.1,   # 10% of total steps used for warmup

    # Random seed for reproducibility
    "seed": 42,

    # Save a checkpoint every N steps (0 = only save at end of epoch)
    "save_steps": 500,

    # Evaluate on validation set every N steps
    "eval_steps": 500,

    # Max gradient norm for gradient clipping
    # Prevents exploding gradients (common in Transformer training)
    "max_grad_norm": 1.0,
}

# ─── Data configuration ───────────────────────────────────────────────────────
DATA_CONFIG = {
    "processed_csv": os.path.join(PROJECT_ROOT, "data", "processed", "merged_dataset.csv"),
    "text_column":   "content",
    "label_column":  "label",
    "train_ratio":   0.80,
    "val_ratio":     0.10,
    "test_ratio":    0.10,
    "random_seed":   42,

    # For quick experiments, limit the training samples.
    # Set to None to use the full dataset.
    # Example: 5000 → trains on 5,000 samples only (completes in ~5 mins on CPU)
    "max_samples": None,
}

# ─── Model save/load paths ────────────────────────────────────────────────────
PATHS = {
    "models_dir":       os.path.join(PROJECT_ROOT, "ml", "models"),
    "bert_model_dir":   os.path.join(PROJECT_ROOT, "ml", "models", "bert_finetuned"),
    "metrics_file":     os.path.join(PROJECT_ROOT, "ml", "models", "bert_metrics.json"),
    "training_log":     os.path.join(PROJECT_ROOT, "ml", "models", "bert_training_log.json"),
}

# ─── Device configuration ─────────────────────────────────────────────────────
# This is handled automatically in train.py using torch.device()
# but we store the preference here.
DEVICE_CONFIG = {
    # "auto" = use GPU (CUDA) if available, else CPU
    # "cpu"  = force CPU (slower but works everywhere)
    # "cuda" = force GPU (will fail if no GPU)
    "device": "auto",
}

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_CONFIG = {
    "level":       "INFO",
    "format":      "%(asctime)s | %(levelname)-8s | %(message)s",
    "date_format": "%Y-%m-%d %H:%M:%S",
}
