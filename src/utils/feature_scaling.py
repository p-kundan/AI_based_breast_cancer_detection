"""
[Input: X (N, D) float tensor, e.g. fusion classifier's concatenated CNN
        embedding + radiomics feature vector]
        │
        ▼
[fit_scaler: per-column mean/std over the fitting split (train)]
        │
        ▼
[apply_scaler: (X - mean) / std, applied identically to train/val/test]
        │
        ▼
[save_scaler/load_scaler: persist alongside a checkpoint so evaluate/predict
 reuse the exact train-fitted statistics rather than refitting per split]
"""

from pathlib import Path

import torch


def fit_scaler(X, eps=1e-6):
    """Fit a per-column standardization scaler.

    The fusion head's input concatenates a CNN embedding (small, roughly
    unit-scale values) with raw radiomics features (shape/first-order/GLCM
    statistics spanning wildly different numeric ranges); feeding that
    straight into Adam makes training unstable. Standardizing first (fit
    on train only, applied identically everywhere) is standard practice
    for exactly this situation.

    Args:
        X (torch.Tensor): Shape (N, D), the fitting split's (e.g. train)
            feature matrix.
        eps (float): Minimum std floor, avoiding division by zero for a
            constant column.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (mean, std), each shape (D,).
    """
    mean = X.mean(dim=0)
    std = X.std(dim=0).clamp_min(eps)
    return mean, std


def apply_scaler(X, mean, std):
    """Apply a fitted scaler to a feature matrix.

    Args:
        X (torch.Tensor): Shape (N, D).
        mean (torch.Tensor): Shape (D,), from `fit_scaler`.
        std (torch.Tensor): Shape (D,), from `fit_scaler`.

    Returns:
        torch.Tensor: Shape (N, D), `(X - mean) / std`.
    """
    return (X - mean) / std


def save_scaler(mean, std, path):
    """Persist a fitted scaler so evaluate/predict can reuse it.

    Args:
        mean (torch.Tensor): Shape (D,), from `fit_scaler`.
        std (torch.Tensor): Shape (D,), from `fit_scaler`.
        path (str | pathlib.Path): File path to write to; parent
            directory created if missing.

    Returns:
        None.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": mean, "std": std}, path)


def load_scaler(path):
    """Load a scaler written by `save_scaler`.

    Args:
        path (str | pathlib.Path): File path to read.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (mean, std).

    Raises:
        FileNotFoundError: If path does not exist.
    """
    state = torch.load(path)
    return state["mean"], state["std"]
