"""
=============================================================================
PHASE 2 — train.py  (Baseline ML Training Script)
=============================================================================
WHAT THIS SCRIPT DOES:
  1. Load the processed dataset (data/processed/merged_dataset.csv)
  2. Apply NLP preprocessing (tokenization, lemmatization, etc.)
  3. Split into Train / Validation / Test sets
  4. Build a TF-IDF vectorizer and fit on training data only
  5. Train 4 different classifiers for comparison
  6. Evaluate each on the validation set
  7. Pick the best classifier based on F1 score
  8. Save the best pipeline (vectorizer + classifier) to disk

USAGE:
  python ml/baseline/train.py

OUTPUT:
  ml/models/tfidf_vectorizer.pkl      ← Fitted TF-IDF vectorizer
  ml/models/baseline_classifier.pkl  ← Best classifier
  ml/models/baseline_pipeline.pkl    ← Full pipeline (preferred for inference)
  ml/models/baseline_metrics.json    ← All model comparison metrics

=============================================================================
CONCEPTUAL EXPLANATION: THE FULL ML PIPELINE
=============================================================================

  RAW TEXT (news article)
       │
       ▼
  [NLP Preprocessing]
    • Lowercase, tokenize, remove stopwords, lemmatize
    • "The President SIGNED an order!" → "president sign order"
       │
       ▼
  [TF-IDF Vectorizer]
    • Transforms the text into a numerical vector
    • Each unique word/bigram in the vocabulary = one dimension
    • Value = TF-IDF weight = how important this word is in THIS document
      relative to how common it is ACROSS ALL documents
    • Output: sparse matrix  (n_samples × max_features)
    • Example: 50,000 articles × 10,000 words → matrix of 500M numbers
      (but 99%+ are zero, so stored efficiently as a sparse matrix)
       │
       ▼
  [Logistic Regression]
    • Takes the TF-IDF vector and outputs a probability
    • Learns: "if words like 'hoax', 'expose', 'elite' appear with high
      TF-IDF weight, push prediction toward FAKE"
    • Outputs: P(FAKE) and P(REAL)  where both sum to 1.0
    • Decision boundary: if P(REAL) > 0.5 → predict REAL
       │
       ▼
  PREDICTION: {"label": "FAKE", "confidence": 0.87}

=============================================================================
UNDERSTANDING TF-IDF  (Term Frequency — Inverse Document Frequency)
=============================================================================

  TF (Term Frequency):
    How often does word W appear in document D?
    TF(W, D) = count(W in D) / total_words(D)

    With sublinear_tf=True (we use this):
    TF(W, D) = 1 + log(count(W in D))
    → Prevents a word appearing 100× from dominating

  IDF (Inverse Document Frequency):
    How rare is word W across ALL documents?
    IDF(W) = log( N / df(W) )
      N     = total number of documents
      df(W) = number of documents containing W

    Intuition: "the" appears in every document → IDF ≈ 0 (useless)
    "hoax" appears in very few documents → IDF is HIGH (very informative)

  TF-IDF(W, D) = TF(W, D) × IDF(W)

  Result: common words get low weight, rare-but-relevant words get high weight

=============================================================================
"""

import os
import sys
import json
import time
import logging
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Scikit-learn imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.naive_bayes             import MultinomialNB, ComplementNB
from sklearn.ensemble                import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm                     import LinearSVC
from sklearn.pipeline                import Pipeline
from sklearn.model_selection         import train_test_split, cross_val_score
from sklearn.metrics                 import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

# Our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ml.baseline.config          import DATA_CONFIG, TFIDF_CONFIG, LR_CONFIG, MODEL_CONFIG, LOG_CONFIG
from ml.baseline.preprocess_text import preprocess_batch

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_CONFIG["level"]),
    format=LOG_CONFIG["format"],
    datefmt=LOG_CONFIG["date_format"],
)
log = logging.getLogger(__name__)

# ─── Ensure model save directory exists ───────────────────────────────────────
os.makedirs(MODEL_CONFIG["models_dir"], exist_ok=True)


# =============================================================================
# STEP 1: Load Dataset
# =============================================================================
def load_dataset() -> pd.DataFrame:
    """
    Load the preprocessed CSV file produced by data/preprocess.py.

    Returns:
        DataFrame with columns: content, label, source
    """
    csv_path = DATA_CONFIG["processed_csv"]
    if not os.path.exists(csv_path):
        log.error(f"Dataset not found: {csv_path}")
        log.error("Please run  data/preprocess.py  first.")
        sys.exit(1)

    log.info(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    log.info(f"Dataset shape: {df.shape}")
    log.info(f"Label distribution:\n{df[DATA_CONFIG['label_column']].value_counts().to_string()}")

    # Drop any rows with missing content or label
    before = len(df)
    df = df.dropna(subset=[DATA_CONFIG["text_column"], DATA_CONFIG["label_column"]])
    if len(df) < before:
        log.warning(f"Dropped {before - len(df)} rows with null values.")

    return df


# =============================================================================
# STEP 2: NLP Preprocessing
# =============================================================================
def apply_nlp_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply tokenization, stopword removal, and lemmatization to the content column.

    Note: We do this BEFORE fitting the TF-IDF vectorizer.
    The vectorizer will then work on already-cleaned tokens.
    """
    log.info("Applying NLP preprocessing (tokenize → stopwords → lemmatize)...")
    log.info("This may take 1-3 minutes for large datasets...")

    start_time = time.time()
    df = df.copy()
    df["processed_content"] = preprocess_batch(
        df[DATA_CONFIG["text_column"]].tolist(),
        show_progress=True
    )

    elapsed = time.time() - start_time
    log.info(f"NLP preprocessing complete in {elapsed:.1f} seconds.")

    # Drop any rows where preprocessing produced an empty string
    before = len(df)
    df = df[df["processed_content"].str.len() > 5]
    if len(df) < before:
        log.warning(f"Dropped {before - len(df)} rows with empty content after NLP.")

    return df


# =============================================================================
# STEP 3: Train / Validation / Test Split
# =============================================================================
def split_dataset(df: pd.DataFrame):
    """
    Split the dataset into Train, Validation, and Test sets.

    Why 3 splits (not just 2)?
    - Train   : What the model learns from
    - Val     : Used to tune hyperparameters (we compare models here)
    - Test    : Final held-out evaluation — NEVER touch during development!

    This prevents "test set leakage" — accidentally overfitting to test data.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df["processed_content"].values
    y = df[DATA_CONFIG["label_column"]].values

    seed = DATA_CONFIG["random_seed"]
    val_test_ratio = DATA_CONFIG["val_ratio"] + DATA_CONFIG["test_ratio"]

    # First split: separate train from (val + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=y   # ← IMPORTANT: ensures label distribution is preserved in each split
    )

    # Second split: separate val from test (50/50 of the temp set)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=seed,
        stratify=y_temp
    )

    log.info(f"\nDataset split:")
    log.info(f"  Train : {len(X_train):,} samples")
    log.info(f"  Val   : {len(X_val):,} samples")
    log.info(f"  Test  : {len(X_test):,} samples (hold-out — not used during training)")

    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# STEP 4: Build TF-IDF Vectorizer
# =============================================================================
def build_tfidf_vectorizer() -> TfidfVectorizer:
    """
    Create a TF-IDF vectorizer with our config.

    IMPORTANT: We fit the vectorizer ONLY on training data.
    If we fit on all data (including test), the vectorizer would "see"
    test words during training — this is called data leakage.
    """
    return TfidfVectorizer(
        max_features=TFIDF_CONFIG["max_features"],
        ngram_range=TFIDF_CONFIG["ngram_range"],
        min_df=TFIDF_CONFIG["min_df"],
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        analyzer=TFIDF_CONFIG["analyzer"],
        stop_words=None,  # We already removed stopwords in preprocess_text.py
    )


# =============================================================================
# STEP 5: Define Classifiers to Compare
# =============================================================================
def get_classifiers() -> dict:
    """
    Return a dictionary of classifier name → sklearn classifier object.

    We compare 4 models so we can pick the best one and explain the tradeoffs.
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=LR_CONFIG["C"],
            max_iter=LR_CONFIG["max_iter"],
            solver=LR_CONFIG["solver"],
            class_weight=LR_CONFIG["class_weight"],
            random_state=LR_CONFIG["random_state"],
            n_jobs=LR_CONFIG["n_jobs"],
        ),

        "Complement Naive Bayes": ComplementNB(
            # Complement NB is better than standard Multinomial NB for
            # imbalanced text datasets. It trains on the COMPLEMENT of each class.
            alpha=0.1,   # Laplace smoothing — prevents zero probability for unseen words
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,    # 200 decision trees
            max_depth=30,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


# =============================================================================
# STEP 6: Compute Metrics
# =============================================================================
def compute_metrics(y_true, y_pred, model_name: str = "") -> dict:
    """
    Compute Accuracy, Precision, Recall, and F1 for a set of predictions.

    WHY ALL 4 METRICS?
    - Accuracy alone is misleading on imbalanced datasets.
      Example: 90% of data is REAL → predicting REAL always = 90% accuracy!
    - Precision: Of all articles predicted FAKE, how many actually are FAKE?
    - Recall: Of all actual FAKE articles, how many did we catch?
    - F1: Harmonic mean of Precision and Recall — best single metric for
      imbalanced classification.

    Args:
        y_true: Ground-truth labels
        y_pred: Model predictions
        model_name: Name to include in log output

    Returns:
        Dictionary of metric names → float values
    """
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # Per-class F1 for deeper analysis
    f1_fake = f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
    f1_real = f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)

    if model_name:
        log.info(f"\n{'─'*50}")
        log.info(f"Model: {model_name}")
        log.info(f"  Accuracy          : {acc:.4f}  ({acc*100:.2f}%)")
        log.info(f"  Precision (wtd)   : {prec:.4f}")
        log.info(f"  Recall    (wtd)   : {rec:.4f}")
        log.info(f"  F1 Score  (wtd)   : {f1:.4f}")
        log.info(f"  F1 FAKE class     : {f1_fake:.4f}")
        log.info(f"  F1 REAL class     : {f1_real:.4f}")

    return {
        "accuracy":   round(acc,  4),
        "precision":  round(prec, 4),
        "recall":     round(rec,  4),
        "f1_score":   round(f1,   4),
        "f1_fake":    round(f1_fake, 4),
        "f1_real":    round(f1_real, 4),
    }


# =============================================================================
# STEP 7: Save Artifacts
# =============================================================================
def save_artifact(obj, filename: str):
    """
    Serialize a Python object to disk using pickle.

    Pickle converts any Python object (a fitted sklearn model, a vectorizer,
    a dictionary, etc.) into a binary file that can be loaded later without
    re-training.

    Args:
        obj: The Python object to save (vectorizer, classifier, pipeline, etc.)
        filename: Basename of the file (e.g., "baseline_pipeline.pkl")
    """
    path = os.path.join(MODEL_CONFIG["models_dir"], filename)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"  💾 Saved: {path}")
    return path


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================
def train():
    """
    Orchestrate the entire training pipeline.
    This is the function called by __main__.
    """
    log.info("=" * 60)
    log.info("PHASE 2: BASELINE ML TRAINING STARTED")
    log.info("=" * 60)

    # ── Load ─────────────────────────────────────────────────────────────────
    df = load_dataset()

    # ── NLP Preprocessing ────────────────────────────────────────────────────
    df = apply_nlp_preprocessing(df)

    # ── Split ────────────────────────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

    # ── TF-IDF: Fit on train, transform train and val ─────────────────────────
    log.info("\nFitting TF-IDF vectorizer on training data...")
    vectorizer = build_tfidf_vectorizer()

    # fit_transform: Learn the vocabulary from X_train AND transform it
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # transform only (do NOT refit on val/test — they should be unseen!)
    X_val_tfidf   = vectorizer.transform(X_val)
    X_test_tfidf  = vectorizer.transform(X_test)

    vocab_size = len(vectorizer.vocabulary_)
    log.info(f"TF-IDF vocabulary size: {vocab_size:,} tokens")
    log.info(f"Train matrix shape: {X_train_tfidf.shape}  (samples × features)")
    log.info(f"Matrix density: {X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]):.4%}")

    # ── Train & Compare All Classifiers ──────────────────────────────────────
    classifiers   = get_classifiers()
    all_metrics   = {}
    best_f1       = 0.0
    best_name     = None
    best_clf      = None

    log.info("\n" + "=" * 60)
    log.info("TRAINING & COMPARING CLASSIFIERS ON VALIDATION SET")
    log.info("=" * 60)

    for name, clf in classifiers.items():
        log.info(f"\nTraining: {name}...")
        start = time.time()

        try:
            clf.fit(X_train_tfidf, y_train)
        except Exception as e:
            log.error(f"  ❌ Training failed for {name}: {e}")
            continue

        elapsed = time.time() - start
        log.info(f"  Training time: {elapsed:.2f}s")

        # Evaluate on validation set
        y_pred = clf.predict(X_val_tfidf)
        metrics = compute_metrics(y_val, y_pred, model_name=name)
        metrics["training_time_sec"] = round(elapsed, 2)
        all_metrics[name] = metrics

        if metrics["f1_score"] > best_f1:
            best_f1  = metrics["f1_score"]
            best_name = name
            best_clf  = clf

    # ── Announce Best Model ───────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info(f"🏆 BEST MODEL: {best_name}  (Val F1 = {best_f1:.4f})")
    log.info("=" * 60)

    # ── Final Evaluation on Test Set ─────────────────────────────────────────
    log.info("\nFinal evaluation on HELD-OUT TEST SET...")
    log.info("(This is the number to report in your resume!)")

    X_test_vec = vectorizer.transform(X_test)
    y_test_pred = best_clf.predict(X_test_vec)
    test_metrics = compute_metrics(y_test, y_test_pred, model_name=f"{best_name} [TEST SET]")

    log.info("\nFull Classification Report:")
    log.info("\n" + classification_report(
        y_test, y_test_pred,
        target_names=["FAKE (0)", "REAL (1)"]
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)
    log.info("Confusion Matrix:")
    log.info(f"  True  FAKE predicted as FAKE: {cm[0,0]:,}  (True Negatives)")
    log.info(f"  True  FAKE predicted as REAL: {cm[0,1]:,}  (False Positives)")
    log.info(f"  True  REAL predicted as FAKE: {cm[1,0]:,}  (False Negatives)")
    log.info(f"  True  REAL predicted as REAL: {cm[1,1]:,}  (True Positives)")

    # ── Save Artifacts ────────────────────────────────────────────────────────
    log.info("\nSaving model artifacts...")

    # 1. Save TF-IDF vectorizer separately (needed for inference)
    save_artifact(vectorizer, MODEL_CONFIG["tfidf_filename"])

    # 2. Save best classifier separately
    save_artifact(best_clf, MODEL_CONFIG["classifier_filename"])

    # 3. Save as a sklearn Pipeline — most convenient for inference!
    #    Pipeline chains steps: text → tfidf → classifier
    #    pipeline.predict(["raw text string"]) works directly!
    best_pipeline = Pipeline([
        ("tfidf",      vectorizer),
        ("classifier", best_clf),
    ])
    save_artifact(best_pipeline, MODEL_CONFIG["pipeline_filename"])

    # 4. Save all metrics to JSON
    output_metrics = {
        "best_model":    best_name,
        "test_metrics":  test_metrics,
        "all_val_metrics": all_metrics,
        "tfidf_vocab_size": vocab_size,
        "dataset_sizes": {
            "train": len(X_train),
            "val":   len(X_val),
            "test":  len(X_test),
        }
    }
    metrics_path = os.path.join(MODEL_CONFIG["models_dir"], MODEL_CONFIG["metrics_filename"])
    with open(metrics_path, "w") as f:
        json.dump(output_metrics, f, indent=2)
    log.info(f"  💾 Saved metrics: {metrics_path}")

    # ── Save test data for evaluate.py ───────────────────────────────────────
    test_data_path = os.path.join(MODEL_CONFIG["models_dir"], "test_data.pkl")
    save_artifact({"X_test": X_test, "y_test": y_test}, "test_data.pkl")

    log.info("\n" + "=" * 60)
    log.info("✅ TRAINING COMPLETE")
    log.info("=" * 60)
    log.info(f"\n  Best model   : {best_name}")
    log.info(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
    log.info(f"  Test F1 Score: {test_metrics['f1_score']:.4f}")
    log.info(f"\n  Run  ml/baseline/evaluate.py  for detailed evaluation.")
    log.info(f"  Run  ml/baseline/predict.py   for single prediction demo.")

    return best_pipeline, output_metrics


# =============================================================================
# Entry point
# =============================================================================
if __name__ == "__main__":
    train()
