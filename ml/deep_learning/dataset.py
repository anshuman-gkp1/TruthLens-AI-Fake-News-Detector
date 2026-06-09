"""
=============================================================================
PHASE 3 — dataset.py  (PyTorch Dataset for BERT)
=============================================================================
PURPOSE:
  Define a custom PyTorch Dataset class that:
  1. Takes raw text + labels
  2. Tokenizes text using BERT's tokenizer
  3. Returns input_ids, attention_mask, and label tensors
  4. Works with PyTorch's DataLoader for batching and shuffling

CORE CONCEPTS EXPLAINED HERE:
  • Tokenization (BERT-style)
  • Input IDs
  • Attention Mask
  • Token Type IDs
  • [CLS] and [SEP] tokens
  • PyTorch Dataset and DataLoader pattern
=============================================================================

WHAT IS BERT TOKENIZATION? (Visual explanation)
─────────────────────────────────────────────────
Input text: "Scientists discover cure for cancer"

BERT Tokenizer output:
  [CLS] scientists discover cure for cancer [SEP] [PAD] [PAD] ...

  Token IDs:    [101, 4211, 8174, 5008, 2005, 4456, 102, 0, 0, ...]
  Attention:    [  1,    1,    1,    1,    1,    1,   1, 0, 0, ...]

① [CLS] (ID=101): Classification token — ALWAYS first.
   BERT learns to put a "summary" of the whole sequence here.
   This is the token we'll use for classification.

② [SEP] (ID=102): Separator token — marks end of sentence/segment.

③ [PAD] (ID=0): Padding token — fills up to max_length.
   We create an attention_mask to tell BERT "ignore these PAD tokens".

④ Attention Mask:
   1 = real token (attend to it)
   0 = padding   (ignore it)
   BERT's self-attention mechanism uses this mask so PAD tokens
   don't influence the representation of real tokens.

⑤ WordPiece Subword Tokenization:
   "unbelievable" → ["un", "##believable"]
   "##" prefix means "continuation of previous token"
   This handles rare/unknown words gracefully — no <UNK> problem.

=============================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from transformers import BertTokenizer, AutoTokenizer
import logging

log = logging.getLogger(__name__)


class FakeNewsDataset(Dataset):
    """
    Custom PyTorch Dataset for fake news classification.

    Inherits from torch.utils.data.Dataset and implements:
      __len__()     → Returns number of samples
      __getitem__() → Returns a single tokenized sample by index

    PyTorch's DataLoader will call these methods automatically
    to batch and shuffle data during training.

    Args:
        texts:      List or array of raw text strings
        labels:     List or array of integer labels (0=FAKE, 1=REAL)
        tokenizer:  A HuggingFace tokenizer (pre-loaded)
        max_length: Maximum token sequence length (default: 256)
    """

    def __init__(
        self,
        texts,
        labels,
        tokenizer,
        max_length: int = 256,
    ):
        self.texts     = list(texts)
        self.labels    = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

        assert len(self.texts) == len(self.labels), (
            f"Mismatch: {len(self.texts)} texts but {len(self.labels)} labels"
        )
        log.debug(f"FakeNewsDataset created with {len(self.texts)} samples")

    def __len__(self) -> int:
        """
        Required by PyTorch Dataset.
        DataLoader uses this to know when to stop iterating.
        """
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        """
        Required by PyTorch Dataset.
        Called by DataLoader for each sample index.

        Returns a dictionary with PyTorch tensors for one sample:
          - input_ids:      Token IDs  [max_length]
          - attention_mask: 1/0 mask   [max_length]
          - label:          Integer 0 or 1  (scalar)

        The tensors are what BERT's forward() method expects.
        """
        text  = str(self.texts[idx])
        label = int(self.labels[idx])

        # ── Tokenize the text ─────────────────────────────────────────────────
        # tokenizer() automatically:
        #   1. Applies WordPiece tokenization
        #   2. Adds [CLS] at start and [SEP] at end
        #   3. Truncates to max_length
        #   4. Pads shorter sequences to max_length
        #   5. Creates attention_mask (1 for real tokens, 0 for padding)
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,          # Cut if text > max_length
            padding="max_length",     # Pad if text < max_length
            return_tensors="pt",      # Return PyTorch tensors
            return_attention_mask=True,
            return_token_type_ids=False,  # Not needed for single-sentence tasks
        )

        # encoding["input_ids"] has shape [1, max_length] due to batching in tokenizer
        # .squeeze(0) removes the batch dimension → shape [max_length]
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
        }


def create_data_loaders(
    train_texts, train_labels,
    val_texts,   val_labels,
    test_texts,  test_labels,
    tokenizer,
    batch_size:  int = 16,
    max_length:  int = 256,
    num_workers: int = 0,
) -> tuple:
    """
    Create PyTorch DataLoader objects for train, val, and test sets.

    WHY DataLoader?
    • Automatically batches samples (e.g., groups 16 samples into one batch)
    • Shuffles training data each epoch (prevents the model memorizing order)
    • Can use multiple CPU workers for parallel data loading (num_workers)
    • Handles the transfer of data to GPU if needed

    Args:
        *_texts, *_labels: Split text arrays from train_test_split
        tokenizer:  Pre-loaded HuggingFace tokenizer
        batch_size: Samples per batch (16 recommended for BERT)
        max_length: Max token sequence length
        num_workers: CPU workers for data loading (0 = main process, safe on Windows)

    Returns:
        (train_loader, val_loader, test_loader) — three DataLoader objects
    """
    train_dataset = FakeNewsDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset   = FakeNewsDataset(val_texts,   val_labels,   tokenizer, max_length)
    test_dataset  = FakeNewsDataset(test_texts,  test_labels,  tokenizer, max_length)

    log.info(f"Dataset sizes — Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Test: {len(test_dataset):,}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # ← Shuffle training data each epoch
        num_workers=num_workers,
        pin_memory=True,       # Speed up CPU→GPU transfer
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,  # No gradients in eval → can use larger batch
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    log.info(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | Test batches: {len(test_loader)}")
    return train_loader, val_loader, test_loader


# ─── Tokenizer factory ────────────────────────────────────────────────────────
def load_tokenizer(model_name: str = "bert-base-uncased") -> AutoTokenizer:
    """
    Load the HuggingFace tokenizer for a given model.

    AutoTokenizer automatically picks the correct tokenizer class
    for the given model name (BertTokenizer for BERT,
    RobertaTokenizer for RoBERTa, etc.)

    The tokenizer is downloaded once and cached in ~/.cache/huggingface/
    Subsequent runs use the cached version.
    """
    log.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,  # Use the Rust-based fast tokenizer (10-100× faster)
    )
    log.info(f"Tokenizer vocab size: {tokenizer.vocab_size:,}")
    return tokenizer


# ─── Quick self-test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print("Loading tokenizer (downloads ~500MB on first run)...")
    tok = load_tokenizer("bert-base-uncased")

    # Demo tokenization
    sample_text  = "Scientists discover a cure for cancer using natural herbs found in the Amazon."
    sample_label = 0  # FAKE

    encoding = tok(
        sample_text,
        max_length=64,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    print(f"\nOriginal text: {sample_text}")
    print(f"\nTokens: {tok.convert_ids_to_tokens(encoding['input_ids'][0])}")
    print(f"\ninput_ids shape      : {encoding['input_ids'].shape}")
    print(f"attention_mask shape : {encoding['attention_mask'].shape}")
    print(f"\nFirst 10 input_ids   : {encoding['input_ids'][0][:10].tolist()}")
    print(f"First 10 attention   : {encoding['attention_mask'][0][:10].tolist()}")
    print(f"\n[CLS]=101  [SEP]=102  [PAD]=0  — do you see them?")

    # Demo Dataset
    texts  = [sample_text, "The president signed the bill into law today."]
    labels = [0, 1]
    ds = FakeNewsDataset(texts, labels, tok, max_length=64)
    print(f"\nDataset length: {len(ds)}")
    sample = ds[0]
    print(f"Sample keys: {list(sample.keys())}")
    print(f"input_ids  : {sample['input_ids'][:8]}")
    print(f"label      : {sample['label']}  (0=FAKE, 1=REAL)")
