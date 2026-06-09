"""
=============================================================================
PHASE 1 — Dataset Exploration & Statistics
=============================================================================
PURPOSE:
  After running preprocess.py, run this script to get a deep understanding
  of your data before building any model. Good data exploration prevents
  bad model decisions later.

WHAT IT DOES:
  1. Load the processed merged_dataset.csv
  2. Print detailed label distribution
  3. Analyze text length statistics
  4. Find the most common words in FAKE vs REAL articles
  5. Check for any remaining data quality issues
  6. Generate a simple word cloud summary (printed, not graphical)
=============================================================================
"""

import os
import re
import sys
import collections

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(SCRIPT_DIR, "processed")
OUTPUT_CSV    = os.path.join(PROCESSED_DIR, "merged_dataset.csv")

# ---------------------------------------------------------------------------
# Load the processed dataset
# ---------------------------------------------------------------------------
if not os.path.exists(OUTPUT_CSV):
    print(f"❌ File not found: {OUTPUT_CSV}")
    print("   Please run  data/preprocess.py  first.")
    sys.exit(1)

print("Loading processed dataset...")
df = pd.read_csv(OUTPUT_CSV)

print(f"\n✅ Loaded {len(df):,} rows with columns: {list(df.columns)}")

# ---------------------------------------------------------------------------
# 1. Label Distribution
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("1. LABEL DISTRIBUTION")
print("="*60)

label_counts = df["label"].value_counts().sort_index()
for label, count in label_counts.items():
    name = "REAL" if label == 1 else "FAKE"
    pct  = count / len(df) * 100
    bar  = "█" * int(pct / 2)
    print(f"  {name} ({label}): {count:>6,}  [{bar:<50}] {pct:.1f}%")

# ---------------------------------------------------------------------------
# 2. Source Distribution
# ---------------------------------------------------------------------------
if "source" in df.columns:
    print("\n" + "="*60)
    print("2. SOURCE DISTRIBUTION")
    print("="*60)
    for src, count in df["source"].value_counts().items():
        pct = count / len(df) * 100
        print(f"  {src:<12}: {count:>6,}  ({pct:.1f}%)")

# ---------------------------------------------------------------------------
# 3. Text Length Statistics
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("3. TEXT LENGTH STATISTICS (characters)")
print("="*60)

df["text_len"] = df["content"].str.len()

for label in [0, 1]:
    name    = "REAL" if label == 1 else "FAKE"
    subset  = df[df["label"] == label]["text_len"]
    print(f"\n  {name} articles:")
    print(f"    Min    : {subset.min():,}")
    print(f"    Max    : {subset.max():,}")
    print(f"    Mean   : {subset.mean():,.0f}")
    print(f"    Median : {subset.median():,.0f}")
    print(f"    Std    : {subset.std():,.0f}")

print("\n" + "="*60)
print("3b. TEXT LENGTH STATISTICS (words)")
print("="*60)

df["word_count"] = df["content"].str.split().str.len()
for label in [0, 1]:
    name   = "REAL" if label == 1 else "FAKE"
    subset = df[df["label"] == label]["word_count"]
    print(f"\n  {name} articles:")
    print(f"    Mean words   : {subset.mean():.0f}")
    print(f"    Median words : {subset.median():.0f}")

# ---------------------------------------------------------------------------
# 4. Top Words in FAKE vs REAL articles
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("4. TOP 20 WORDS: FAKE vs REAL")
print("="*60)

# Common English stopwords (we'll use a simple built-in list here)
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall", "can",
    "not", "no", "nor", "so", "yet", "both", "either", "as", "if",
    "than", "then", "that", "this", "these", "those", "it", "its",
    "he", "she", "they", "we", "i", "you", "his", "her", "their",
    "our", "your", "my", "me", "him", "us", "them", "said", "he",
    "she", "s", "t", "re", "ll", "ve", "d", "m"
}

def get_top_words(texts: pd.Series, n: int = 20) -> list:
    """Count the most common meaningful words in a series of texts."""
    all_words = []
    for text in texts:
        words = str(text).split()
        # Filter stopwords and short tokens
        words = [w for w in words if w not in STOPWORDS and len(w) > 3]
        all_words.extend(words)
    counter = collections.Counter(all_words)
    return counter.most_common(n)

fake_texts = df[df["label"] == 0]["content"]
real_texts = df[df["label"] == 1]["content"]

fake_top = get_top_words(fake_texts)
real_top = get_top_words(real_texts)

print(f"\n  {'FAKE Top Words':<30} | {'REAL Top Words':<30}")
print(f"  {'-'*30}-+-{'-'*30}")
for (fw, fc), (rw, rc) in zip(fake_top[:15], real_top[:15]):
    print(f"  {fw:<20} {fc:>8,}   | {rw:<20} {rc:>8,}")

# ---------------------------------------------------------------------------
# 5. Data Quality Check
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("5. DATA QUALITY CHECK")
print("="*60)

null_count = df["content"].isnull().sum()
empty_count = (df["content"].str.strip() == "").sum()
dup_count = df["content"].duplicated().sum()
short_count = (df["content"].str.len() < 50).sum()

print(f"  Null content rows       : {null_count}")
print(f"  Empty content rows      : {empty_count}")
print(f"  Duplicate content rows  : {dup_count}")
print(f"  Very short (<50 chars)  : {short_count}")

if null_count + empty_count + dup_count == 0:
    print("\n  ✅ Dataset is clean and ready for training!")
else:
    print("\n  ⚠️  Some issues remain. Consider re-running preprocess.py.")

# ---------------------------------------------------------------------------
# 6. Train / Validation / Test Split Preview
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("6. TRAIN / VAL / TEST SPLIT PREVIEW (80/10/10)")
print("="*60)

total = len(df)
train_n = int(total * 0.80)
val_n   = int(total * 0.10)
test_n  = total - train_n - val_n

print(f"  Total    : {total:,}")
print(f"  Training : {train_n:,}  (80%)")
print(f"  Val      : {val_n:,}  (10%)")
print(f"  Test     : {test_n:,}  (10%)")

print("\n✅ Exploration complete. Ready to move to Phase 2: Baseline ML Model.")
