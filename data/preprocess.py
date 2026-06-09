"""
=============================================================================
PHASE 1 — Dataset Preprocessing & Merging
=============================================================================
PURPOSE:
  Take the raw downloaded datasets and produce a single clean CSV file
  ready for machine learning: data/processed/merged_dataset.csv

WHAT THIS SCRIPT DOES (step by step):
  1. Load Fake.csv and True.csv (Kaggle dataset)
  2. Label them: 0 = FAKE, 1 = REAL
  3. Merge title + text into a single "content" column
  4. Load LIAR dataset and map its 6-way labels to binary (fake/real)
  5. Concatenate all datasets together
  6. Clean the text (lowercase, remove noise, etc.)
  7. Remove duplicates and nulls
  8. Shuffle and save to data/processed/merged_dataset.csv
  9. Print statistics about the final dataset

OUTPUT:
  data/processed/merged_dataset.csv
    - content : cleaned text string (combined title + body)
    - label   : integer  0 = FAKE,  1 = REAL
    - source  : string   "kaggle" or "liar"
=============================================================================
"""

import os
import re
import sys
import logging

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Configure logging — logs appear on terminal AND saved to a log file
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths — everything is relative to THIS script's directory
# ---------------------------------------------------------------------------
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
RAW_DIR        = os.path.join(SCRIPT_DIR, "raw")
PROCESSED_DIR  = os.path.join(SCRIPT_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

FAKE_CSV    = os.path.join(RAW_DIR, "Fake.csv")
TRUE_CSV    = os.path.join(RAW_DIR, "True.csv")
LIAR_TRAIN  = os.path.join(RAW_DIR, "liar", "train.tsv")
OUTPUT_CSV  = os.path.join(PROCESSED_DIR, "merged_dataset.csv")

# ---------------------------------------------------------------------------
# LABEL MAPPING for LIAR dataset
# ---------------------------------------------------------------------------
# LIAR has 6 fine-grained labels. We map them to binary:
#   FAKE (0): pants-fire, false, barely-true
#   REAL (1): mostly-true, true, half-true
LIAR_LABEL_MAP = {
    "pants-fire":  0,   # Completely false — clearly FAKE
    "false":       0,   # False — FAKE
    "barely-true": 0,   # Barely true — treat as FAKE (conservative approach)
    "half-true":   1,   # Half true — treat as REAL (it has real elements)
    "mostly-true": 1,   # Mostly true — REAL
    "true":        1,   # Completely true — REAL
}

# ---------------------------------------------------------------------------
# TEXT CLEANING FUNCTION
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Clean a single string of news text.

    Steps (in order):
      1. Convert to lowercase — 'CNN' and 'cnn' are the same word
      2. Remove URLs (http://...) — they don't carry semantic meaning for NLP
      3. Remove email addresses
      4. Remove HTML tags (<p>, <br>, etc.) — some articles still have markup
      5. Remove special characters, keeping only letters and spaces
      6. Collapse multiple whitespace into a single space
      7. Strip leading/trailing whitespace

    Args:
        text: Raw news text string.

    Returns:
        Cleaned, lowercased text string.
    """
    if not isinstance(text, str):
        # If the value is NaN, None, or a number — return empty string
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    #    Regex explanation:
    #    https?:// → matches http:// or https://
    #    \S+       → matches any non-whitespace characters after the domain
    text = re.sub(r"https?://\S+", " ", text)

    # 3. Remove email addresses
    #    \S+@\S+ → anything@anything pattern
    text = re.sub(r"\S+@\S+", " ", text)

    # 4. Remove HTML tags
    #    <[^>]+> → matches < followed by anything except >, then >
    text = re.sub(r"<[^>]+>", " ", text)

    # 5. Keep only alphabets and spaces — remove digits and punctuation
    #    [^a-z\s] → match anything that is NOT a lowercase letter or whitespace
    text = re.sub(r"[^a-z\s]", " ", text)

    # 6. Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)

    # 7. Strip edges
    text = text.strip()

    return text


# ---------------------------------------------------------------------------
# STEP 1 & 2: Load Kaggle Fake.csv and True.csv
# ---------------------------------------------------------------------------
def load_kaggle_data() -> pd.DataFrame:
    """
    Load the Kaggle Fake and Real News dataset.

    Returns a DataFrame with columns: content, label, source
    """
    if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
        log.warning("Kaggle dataset files not found. Skipping Kaggle data.")
        log.warning(f"  Expected: {FAKE_CSV}")
        log.warning(f"  Expected: {TRUE_CSV}")
        return pd.DataFrame()

    log.info("Loading Kaggle dataset...")
    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    log.info(f"  Fake.csv: {len(fake_df):,} rows")
    log.info(f"  True.csv: {len(true_df):,} rows")

    # Add labels: 0 = FAKE, 1 = REAL
    fake_df["label"] = 0
    true_df["label"] = 1

    # Combine into one DataFrame
    kaggle_df = pd.concat([fake_df, true_df], ignore_index=True)

    # Merge title and text into a single "content" field
    # We concatenate because the title often contains the most telling signal
    kaggle_df["content"] = (
        kaggle_df.get("title", pd.Series([""] * len(kaggle_df))).fillna("").astype(str)
        + " "
        + kaggle_df.get("text", pd.Series([""] * len(kaggle_df))).fillna("").astype(str)
    )

    # Keep only what we need
    kaggle_df = kaggle_df[["content", "label"]].copy()
    kaggle_df["source"] = "kaggle"

    log.info(f"  Kaggle combined: {len(kaggle_df):,} rows")
    return kaggle_df


# ---------------------------------------------------------------------------
# STEP 3 & 4: Load LIAR dataset
# ---------------------------------------------------------------------------
def load_liar_data() -> pd.DataFrame:
    """
    Load the LIAR dataset from local TSV files (downloaded by download_datasets.py).

    LIAR columns (index-based because it has no header by default):
      0: ID
      1: label (6-class string)
      2: statement (the claim text)
      3: subject(s)
      4: speaker
      5: speaker's job
      6: state info
      7: party affiliation
      8: barely true counts
      9: false counts
      10: half true counts
      11: mostly true counts
      12: pants on fire counts
      13: context (venue/location of statement)

    We only need column 1 (label) and column 2 (statement).
    """
    if not os.path.exists(LIAR_TRAIN):
        log.warning("LIAR dataset not found. Skipping LIAR data.")
        log.warning(f"  Expected: {LIAR_TRAIN}")
        log.warning("  Run download_datasets.py first to auto-download LIAR.")
        return pd.DataFrame()

    log.info("Loading LIAR dataset...")

    # LIAR TSV has no header row
    liar_df = pd.read_csv(
        LIAR_TRAIN,
        sep="\t",
        header=None,
        names=[
            "id", "label_str", "statement", "subjects", "speaker",
            "speaker_job", "state", "party", "barely_true_count",
            "false_count", "half_true_count", "mostly_true_count",
            "pants_fire_count", "context"
        ]
    )

    log.info(f"  LIAR train rows: {len(liar_df):,}")
    log.info(f"  Label distribution:\n{liar_df['label_str'].value_counts().to_string()}")

    # Map 6-class labels to binary
    liar_df["label"] = liar_df["label_str"].map(LIAR_LABEL_MAP)

    # Drop rows where label could not be mapped (shouldn't happen with standard LIAR)
    before = len(liar_df)
    liar_df = liar_df.dropna(subset=["label"])
    if len(liar_df) < before:
        log.warning(f"  Dropped {before - len(liar_df)} rows with unmapped labels.")

    liar_df["label"] = liar_df["label"].astype(int)
    liar_df["content"] = liar_df["statement"].fillna("").astype(str)
    liar_df["source"] = "liar"

    liar_df = liar_df[["content", "label", "source"]].copy()
    log.info(f"  LIAR processed: {len(liar_df):,} rows")
    return liar_df


# ---------------------------------------------------------------------------
# STEP 5 & 6: Merge, Clean, Deduplicate
# ---------------------------------------------------------------------------
def preprocess_and_save():
    """
    Main function that orchestrates the entire preprocessing pipeline.
    """
    log.info("=" * 60)
    log.info("PHASE 1: Dataset Preprocessing Started")
    log.info("=" * 60)

    # Load both sources
    kaggle_df = load_kaggle_data()
    liar_df   = load_liar_data()

    # Combine available data
    all_dfs = [df for df in [kaggle_df, liar_df] if not df.empty]
    if not all_dfs:
        log.error("No datasets available! Please download at least one dataset.")
        sys.exit(1)

    merged_df = pd.concat(all_dfs, ignore_index=True)
    log.info(f"\nAfter merging: {len(merged_df):,} total rows")

    # ----- Clean the content column -----
    log.info("Cleaning text content...")
    merged_df["content"] = merged_df["content"].apply(clean_text)

    # ----- Remove rows where content is empty after cleaning -----
    before = len(merged_df)
    merged_df = merged_df[merged_df["content"].str.len() > 20]  # At least 20 characters
    log.info(f"Removed {before - len(merged_df):,} rows with very short/empty content.")

    # ----- Remove duplicate content rows -----
    before = len(merged_df)
    merged_df = merged_df.drop_duplicates(subset=["content"])
    log.info(f"Removed {before - len(merged_df):,} duplicate rows.")

    # ----- Shuffle the dataset (important for training!) -----
    # We use a fixed random seed so results are reproducible
    merged_df = merged_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # ----- Final statistics -----
    log.info("\n" + "=" * 60)
    log.info("FINAL DATASET STATISTICS")
    log.info("=" * 60)
    log.info(f"Total samples    : {len(merged_df):,}")
    log.info(f"FAKE (label=0)   : {(merged_df['label'] == 0).sum():,}")
    log.info(f"REAL (label=1)   : {(merged_df['label'] == 1).sum():,}")
    log.info(f"Sources          : {merged_df['source'].value_counts().to_dict()}")
    log.info(f"Avg content len  : {merged_df['content'].str.len().mean():.0f} chars")

    # Check class balance
    fake_pct = (merged_df['label'] == 0).mean() * 100
    real_pct = (merged_df['label'] == 1).mean() * 100
    log.info(f"Class balance    : {fake_pct:.1f}% FAKE | {real_pct:.1f}% REAL")
    if abs(fake_pct - real_pct) > 20:
        log.warning("⚠️  Dataset is significantly imbalanced. Consider using class weights during training.")

    # ----- Save to CSV -----
    merged_df.to_csv(OUTPUT_CSV, index=False)
    log.info(f"\n✅ Saved processed dataset to: {OUTPUT_CSV}")
    log.info("➡️  Next step: Run  ml/baseline/train.py  to train the baseline model.")

    return merged_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = preprocess_and_save()

    # Show a sample of the final data
    print("\nSample rows from processed dataset:")
    print(df[["content", "label", "source"]].head(5).to_string(max_colwidth=80))
