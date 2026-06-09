"""
=============================================================================
PHASE 1 — Dataset Download Guide
=============================================================================
This script verifies that your raw dataset files are present and prints
basic statistics about them so you know what you're working with.

Datasets you need to manually download:
-----------------------------------------------------------------------
1. Fake and Real News Dataset (Kaggle)
   URL: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
   Files to place in data/raw/:
     - Fake.csv
     - True.csv

2. LIAR Dataset (University of California Santa Barbara)
   URL: https://huggingface.co/datasets/liar
   Or: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
   Files to place in data/raw/:
     - train.tsv
     - valid.tsv
     - test.tsv

   NOTE: We use the HuggingFace datasets library to auto-download LIAR.
         Run: pip install datasets
         Then run this script — it will download LIAR automatically.

3. ISOT Fake News Dataset (University of Victoria)
   URL: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/
   Same files as Kaggle dataset — Fake.csv and True.csv (different split)
=============================================================================
"""

import os
import sys

# ---------------------------------------------------------------------------
# Step 1: Check that required packages are available
# ---------------------------------------------------------------------------
try:
    import pandas as pd
    import numpy as np
    print("✅ pandas and numpy are available.")
except ImportError:
    print("❌ Missing: pandas or numpy. Run: pip install pandas numpy")
    sys.exit(1)

try:
    from datasets import load_dataset
    print("✅ HuggingFace datasets library is available.")
    HF_AVAILABLE = True
except ImportError:
    print("⚠️  HuggingFace datasets not found. LIAR auto-download will be skipped.")
    print("   Run: pip install datasets")
    HF_AVAILABLE = False

# ---------------------------------------------------------------------------
# Step 2: Define expected file paths
# ---------------------------------------------------------------------------

# Resolve the data/raw directory relative to THIS script's location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR    = os.path.join(SCRIPT_DIR, "raw")
os.makedirs(RAW_DIR, exist_ok=True)

FAKE_CSV  = os.path.join(RAW_DIR, "Fake.csv")
TRUE_CSV  = os.path.join(RAW_DIR, "True.csv")
LIAR_DIR  = os.path.join(RAW_DIR, "liar")

# ---------------------------------------------------------------------------
# Step 3: Check Kaggle dataset presence and print stats
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("KAGGLE FAKE & REAL NEWS DATASET")
print("="*60)

if os.path.exists(FAKE_CSV) and os.path.exists(TRUE_CSV):
    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    print(f"✅ Fake.csv  → {len(fake_df):,} rows | Columns: {list(fake_df.columns)}")
    print(f"✅ True.csv  → {len(true_df):,} rows | Columns: {list(true_df.columns)}")

    # Show sample rows
    print("\nSample FAKE article:")
    print(fake_df[['title', 'text']].iloc[0].to_string())
    print("\nSample REAL article:")
    print(true_df[['title', 'text']].iloc[0].to_string())
else:
    print("❌ Fake.csv or True.csv not found in data/raw/")
    print("   Please download from:")
    print("   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
    print(f"   And place the files in: {RAW_DIR}")

# ---------------------------------------------------------------------------
# Step 4: Download LIAR dataset automatically via HuggingFace
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("LIAR DATASET (HuggingFace Auto-Download)")
print("="*60)

if HF_AVAILABLE:
    try:
        print("⏳ Downloading LIAR dataset from HuggingFace Hub...")
        liar = load_dataset("liar")

        print(f"✅ LIAR dataset downloaded successfully!")
        print(f"   Train split : {len(liar['train']):,} samples")
        print(f"   Validation  : {len(liar['validation']):,} samples")
        print(f"   Test        : {len(liar['test']):,} samples")
        print(f"\n   Label classes: {liar['train'].features['label'].names}")

        # Save to TSV files for offline use
        os.makedirs(LIAR_DIR, exist_ok=True)
        for split_name in ["train", "validation", "test"]:
            split_df = liar[split_name].to_pandas()
            out_path = os.path.join(LIAR_DIR, f"{split_name}.tsv")
            split_df.to_csv(out_path, sep="\t", index=False)
            print(f"   💾 Saved → {out_path}")

        print("\nSample LIAR training row:")
        print(liar["train"][0])

    except Exception as e:
        print(f"❌ Error downloading LIAR dataset: {e}")
        print("   You can manually download from:")
        print("   https://www.cs.ucsb.edu/~william/data/liar_dataset.zip")
else:
    print("⏭️  Skipping LIAR download (HuggingFace datasets not installed).")

# ---------------------------------------------------------------------------
# Step 5: Summary
# ---------------------------------------------------------------------------
print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)

datasets_found = []
if os.path.exists(FAKE_CSV):
    datasets_found.append("Fake.csv (Kaggle)")
if os.path.exists(TRUE_CSV):
    datasets_found.append("True.csv (Kaggle)")
if os.path.exists(LIAR_DIR):
    datasets_found.append("LIAR dataset (HuggingFace)")

if datasets_found:
    print(f"✅ Available datasets: {', '.join(datasets_found)}")
else:
    print("⚠️  No datasets found yet. Please follow the download instructions above.")

print("\n➡️  Next step: Run  data/preprocess.py  to clean and merge datasets.")
