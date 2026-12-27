"""
[Input: model (torch.nn.Module), checkpoint_path (best.pt), device]
        │
        ▼
[torch.load(checkpoint_path) ──► model.load_state_dict ──► model.to(device).eval()]
        │
        ▼
[Output: the same model, weights loaded, in eval mode on device]
"""

from pathlib import Path

import torch


def load_checkpoint_for_eval(model, checkpoint_path, device="cpu"):
    """Load a trained checkpoint into `model` and set it up for inference.

    Collapses the load-state-dict / move-to-device / eval-mode triplet
    `scripts/evaluate.py` and `scripts/predict.py` otherwise repeat once
    per model (classifier, U-Net, fusion head).

    Args:
        model (torch.nn.Module): Model whose architecture matches the
            checkpoint's state dict.
        checkpoint_path (str | pathlib.Path): Path to a `best.pt` written
            by `src.training.trainer.Trainer` or
            `src.segmentation.training.train_unet`.
        device (str): torch device string to move `model` to.

    Returns:
        torch.nn.Module: `model`, mutated in place: weights loaded, moved
        to `device`, and in eval mode.

    Raises:
        FileNotFoundError: If checkpoint_path does not exist.
    """
    checkpoint_path = Path(checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model
