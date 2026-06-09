"""
=============================================================================
PHASE 2 — config.py  (Baseline Configuration)
=============================================================================
Why a config file?
  Instead of scattering magic numbers (0.8, 42, 10000...) throughout
  multiple scripts, we centralize every tunable parameter here.
  This is a software engineering best practice — changing one value
  here automatically propagates to train.py and evaluate.py.

In production systems this would live in a YAML or TOML file.
For Phase 2 we keep it as a Python dict for simplicity.
=============================================================================
"""

import os

# ─── Resolve paths relative to the project root ──────────────────────────────
# __file__ is ml/baseline/config.py
# We walk up two levels  →  fake-news-detector/
_BASELINE_DIR   = os.path.dirname(os.path.abspath(__file__))
_ML_DIR         = os.path.dirname(_BASELINE_DIR)
PROJECT_ROOT    = os.path.dirname(_ML_DIR)

# ─── Dataset paths ────────────────────────────────────────────────────────────
DATA_CONFIG = {
    # The merged CSV produced by data/preprocess.py
    "processed_csv": os.path.join(PROJECT_ROOT, "data", "processed", "merged_dataset.csv"),

    # Column names in that CSV
    "text_column":  "content",
    "label_column": "label",

    # Train / Validation / Test split ratios  (must sum to 1.0)
    "train_ratio": 0.80,
    "val_ratio":   0.10,
    "test_ratio":  0.10,

    # Reproducibility seed — use the same seed everywhere
    "random_seed": 42,
}

# ─── TF-IDF Vectorizer hyperparameters ───────────────────────────────────────
TFIDF_CONFIG = {
    # max_features: Only keep the N most frequent terms.
    #   Why cap it? Vocabulary can be 500k+ tokens → memory explosion.
    #   10,000 captures the most useful signal without bloating RAM.
    "max_features": 10_000,

    # ngram_range: (1,2) means use both single words AND word pairs.
    #   Example: "not good" as a bigram carries different meaning than
    #   "not" and "good" separately. Bigrams help catch negation.
    "ngram_range": (1, 2),

    # min_df: Ignore terms that appear in fewer than N documents.
    #   Very rare terms are likely typos or noise.
    "min_df": 2,

    # max_df: Ignore terms that appear in more than X% of documents.
    #   Terms in 95%+ of docs are effectively stopwords (e.g., "the").
    "max_df": 0.95,

    # sublinear_tf: Apply log normalization to term frequencies.
    #   Prevents one word appearing 100 times from dominating.
    #   tf = 1 + log(tf)  instead of raw tf count.
    "sublinear_tf": True,

    # analyzer: Operate at word level (not character level)
    "analyzer": "word",

    # stop_words: Remove English stopwords during vectorization.
    #   "the", "is", "at", "which", "on" carry no classification signal.
    "stop_words": "english",
}

# ─── Logistic Regression hyperparameters ─────────────────────────────────────
LR_CONFIG = {
    # C: Inverse of regularization strength.
    #   Smaller C → stronger regularization (simpler model, less overfitting)
    #   Larger C  → weaker regularization  (complex model, can overfit)
    #   C=1.0 is a reasonable default to start with.
    "C": 1.0,

    # max_iter: Maximum number of gradient descent iterations.
    #   Increase this if you see "ConvergenceWarning" in the output.
    "max_iter": 1000,

    # solver: Algorithm to use for optimization.
    #   "lbfgs" is fast and memory-efficient for multiclass problems.
    #   For binary classification "liblinear" is also excellent.
    "solver": "lbfgs",

    # class_weight: How to handle class imbalance.
    #   "balanced" → sklearn automatically gives more weight to the
    #   minority class so it doesn't get ignored during training.
    "class_weight": "balanced",

    # random_state: For reproducibility when solver uses randomness
    "random_state": 42,

    # n_jobs: Use all CPU cores for parallel processing (-1 = all)
    "n_jobs": -1,
}

# ─── Other ML models to compare ───────────────────────────────────────────────
# We train multiple classifiers so evaluate.py can pick the best one
COMPARE_MODELS = {
    "logistic_regression": True,   # Main model
    "naive_bayes":         True,   # Fast baseline, good for text
    "random_forest":       True,   # Ensemble tree method
    "svm":                 True,   # Strong for high-dim sparse data
}

# ─── Model save paths ─────────────────────────────────────────────────────────
MODEL_CONFIG = {
    # Directory to save all model artifacts
    "models_dir": os.path.join(PROJECT_ROOT, "ml", "models"),

    # Filename for the trained TF-IDF vectorizer
    "tfidf_filename": "tfidf_vectorizer.pkl",

    # Filename for the best trained classifier
    "classifier_filename": "baseline_classifier.pkl",

    # Filename for the full pipeline (vectorizer + classifier together)
    "pipeline_filename": "baseline_pipeline.pkl",

    # Metrics output file
    "metrics_filename": "baseline_metrics.json",
}

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s | %(levelname)-8s | %(message)s",
    "date_format": "%Y-%m-%d %H:%M:%S",
}
