"""
[Input: (N, D) float tensor, concatenated CNN embedding + radiomics feature vector]
        │
        ▼
[Linear(D, hidden_dim) ──► ReLU ──► Linear(hidden_dim, num_classes)]
        │
        ▼
[Output: (N, num_classes) logits]
"""

import torch
import torch.nn as nn


def build_fusion_head(input_dim, hidden_dim=64, num_classes=2, seed=None):
    """Build the fusion classifier's small MLP head (ADR-0002).

    Stage two of the fusion classifier's two-stage training consumes this
    head's output directly: it is trained on the concatenated CNN
    embedding + radiomics feature vector assembled by stage one
    (`src.fusion_classifier.dataset.build_fusion_features`), never on raw
    images, so no convolutional stem is needed here.

    Args:
        input_dim (int): Length of the concatenated input feature vector
            (CNN embedding dim + radiomics feature count).
        hidden_dim (int): Width of the single hidden layer. Kept small per
            the spec's "small MLP/logistic-regression head" decision.
        num_classes (int): Size of the output layer; 2 for Phase 1's
            benign/malignant-only fusion task (ADR-0002).
        seed (int | None): If given, seeds `torch.manual_seed` immediately
            before construction, so the head's random initialization is
            reproducible. Does not affect any later training randomness,
            which `src.training.trainer.Trainer`'s own seed governs.

    Returns:
        torch.nn.Module: A two-layer MLP mapping (N, input_dim) to
        (N, num_classes) logits.
    """
    if seed is not None:
        torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    )
