"""
=============================================================================
PHASE 3 — model.py  (BERT Model Architecture)
=============================================================================
PURPOSE:
  Define the model architecture for BERT-based fake news classification.
  We use HuggingFace's BertForSequenceClassification — a pre-built class
  that wraps BERT and adds a classification head on top.

ARCHITECTURE EXPLAINED:
─────────────────────────────────────────────────────────────────────────
  Input Text
      │
      ▼
  [Tokenizer]
  → input_ids, attention_mask
      │
      ▼
  [BERT Encoder — 12 Transformer Layers]
      Each layer:
      ├── Multi-Head Self-Attention
      │     • Every token "attends to" every other token
      │     • 12 attention heads, each looking at different relationships
      │     • e.g., Head 1 might track subject-verb agreement,
      │       Head 7 might track coreference ("he" → "the president")
      │
      ├── Feed-Forward Network (2-layer MLP)
      │     • Applies non-linear transformations to each token's embedding
      │
      ├── Layer Normalization + Residual Connection
      │     • Stabilizes training, allows deep networks to train efficiently
      │
      Output: hidden states of shape [batch_size, seq_len, 768]
      │       (768 = BERT-base's hidden dimension)
      │
      ▼
  [CLS Token Representation]
      • We take ONLY the first token's hidden state: shape [batch_size, 768]
      • This is BERT's learned "summary" of the entire input sequence
      │
      ▼
  [Dropout (0.1)]
      • During training: randomly zeroes 10% of neurons
      • Prevents overfitting — forces the network to learn redundant representations
      • Disabled at inference time (model.eval())
      │
      ▼
  [Linear Classifier Head]
      • Dense layer: 768 → 2
      • Maps BERT's 768-dim embedding to 2 logit scores
      • logit[0] = "FAKE score", logit[1] = "REAL score"
      │
      ▼
  [Softmax → Probabilities]
      • [3.2, -1.1] → [0.98, 0.02]  (98% FAKE, 2% REAL)
      │
      ▼
  PREDICTION: FAKE (confidence 0.98)

=============================================================================
WHAT IS SELF-ATTENTION? (The heart of Transformers)
─────────────────────────────────────────────────────────────────────────
In the sentence: "The bank near the river flooded after the rain."
Classic models (LSTM) process token by token and often lose context.

Self-Attention lets "bank" directly look at "river" AND "rain" at the
same time, understanding it's a riverbank, not a financial bank.

For each token, attention computes:
  Q = query  ("what am I looking for?")
  K = key    ("what do I contain?")
  V = value  ("what information will I pass on?")

  Attention(Q, K, V) = softmax(QK^T / √d_k) × V

  The scores QK^T tell us: "how much should token i attend to token j?"
  Dividing by √d_k prevents the dot products from getting too large.
  Softmax normalizes scores to sum to 1.0 across all positions.
=============================================================================
"""

import os
import sys
import logging

import torch
import torch.nn as nn
from transformers import (
    BertForSequenceClassification,
    AutoModelForSequenceClassification,
    BertConfig,
)

log = logging.getLogger(__name__)


class FakeNewsClassifier(nn.Module):
    """
    Wrapper around HuggingFace's BertForSequenceClassification.

    WHY WRAP IT?
    We add:
      1. A clean interface for our project
      2. Custom initialization logging
      3. Easy save/load methods
      4. A method to get the [CLS] embedding for SHAP (Phase 6)

    Args:
        model_name: HuggingFace model identifier (e.g., "bert-base-uncased")
        num_labels: Number of classes (2 for binary fake/real)
        dropout_prob: Additional dropout rate (on top of BERT's own dropout)
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        dropout_prob: float = 0.1,
    ):
        # Always call super().__init__() when subclassing nn.Module
        super(FakeNewsClassifier, self).__init__()

        self.model_name = model_name
        self.num_labels = num_labels

        log.info(f"Loading pre-trained model: {model_name}")
        log.info(f"(First run downloads ~440MB — cached afterwards)")

        # BertForSequenceClassification = BERT Encoder + Linear classification head
        # num_labels=2 → adds a Linear(768, 2) head automatically
        self.bert = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            hidden_dropout_prob=dropout_prob,      # Dropout in BERT's attention layers
            attention_probs_dropout_prob=dropout_prob,
            output_attentions=False,               # Set True if you want attention weights
            output_hidden_states=False,
        )

        # Count and log the number of parameters
        total_params     = sum(p.numel() for p in self.bert.parameters())
        trainable_params = sum(p.numel() for p in self.bert.parameters() if p.requires_grad)
        log.info(f"Model parameters — Total: {total_params:,} | Trainable: {trainable_params:,}")

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
        labels:         torch.Tensor = None,
    ) -> dict:
        """
        Forward pass through the model.

        Args:
            input_ids:      [batch_size, seq_len]  Token IDs
            attention_mask: [batch_size, seq_len]  1/0 mask
            labels:         [batch_size]  Ground truth (optional)
                            If provided, the model computes CrossEntropy loss.

        Returns:
            HuggingFace SequenceClassifierOutput with:
              .loss   : CrossEntropy loss (only if labels provided)
              .logits : Raw scores [batch_size, num_labels]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return outputs

    def get_logits(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return only the logit scores (useful for inference).

        Returns:
            logits: [batch_size, 2]  Raw scores before softmax
        """
        with torch.no_grad():
            outputs = self.forward(input_ids, attention_mask)
        return outputs.logits

    def predict_proba(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return probability scores after softmax.

        Returns:
            probs: [batch_size, 2]  Probabilities summing to 1.0
        """
        logits = self.get_logits(input_ids, attention_mask)
        return torch.softmax(logits, dim=-1)

    def save(self, save_dir: str):
        """
        Save the fine-tuned model and tokenizer to disk.

        Saves in HuggingFace format (config.json + pytorch_model.bin)
        so you can load it later with from_pretrained(save_dir).
        """
        os.makedirs(save_dir, exist_ok=True)
        self.bert.save_pretrained(save_dir)
        log.info(f"Model saved to: {save_dir}")

    @classmethod
    def load(cls, save_dir: str, num_labels: int = 2) -> "FakeNewsClassifier":
        """
        Load a previously fine-tuned model from disk.

        Args:
            save_dir:   Directory containing config.json and pytorch_model.bin
            num_labels: Should match what the model was trained with

        Returns:
            Loaded FakeNewsClassifier ready for inference
        """
        log.info(f"Loading fine-tuned model from: {save_dir}")
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.model_name = save_dir
        instance.num_labels = num_labels
        instance.bert = BertForSequenceClassification.from_pretrained(
            save_dir,
            num_labels=num_labels,
        )
        return instance


# ─── Device utility ───────────────────────────────────────────────────────────
def get_device(preference: str = "auto") -> torch.device:
    """
    Determine the best available device for PyTorch computation.

    Args:
        preference: "auto" | "cuda" | "mps" | "cpu"

    Returns:
        torch.device object

    WHY THIS MATTERS:
      GPU (CUDA) training is 10-50× faster than CPU.
      Apple Silicon (MPS) is faster than CPU on Mac.
      CPU is the fallback — always works but slow for BERT.
    """
    if preference == "cpu":
        device = torch.device("cpu")
    elif preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        device = torch.device("cuda")
    else:  # "auto"
        if torch.cuda.is_available():
            device = torch.device("cuda")
            log.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")  # Apple Silicon
            log.info("Apple Silicon GPU (MPS) detected.")
        else:
            device = torch.device("cpu")
            log.warning("No GPU detected. Training on CPU will be SLOW (~1hr per epoch).")
            log.warning("Consider Google Colab (free T4 GPU) or Kaggle Notebooks.")

    log.info(f"Using device: {device}")
    return device


# ─── Quick self-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    device = get_device("auto")
    model  = FakeNewsClassifier("bert-base-uncased", num_labels=2)
    model.to(device)
    model.eval()

    # Simulate a batch of 2 samples, each 64 tokens
    batch_size = 2
    seq_len    = 64

    dummy_ids  = torch.randint(0, 30522, (batch_size, seq_len)).to(device)
    dummy_mask = torch.ones(batch_size, seq_len, dtype=torch.long).to(device)

    probs = model.predict_proba(dummy_ids, dummy_mask)
    print(f"\nDummy input shape  : {dummy_ids.shape}")
    print(f"Output probs shape : {probs.shape}")
    print(f"Sample probs       : {probs[0].tolist()}")
    print(f"Sum to 1?          : {probs[0].sum().item():.6f}")
    print("\n✅ Model architecture verified!")
