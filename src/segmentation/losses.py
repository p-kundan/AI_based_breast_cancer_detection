"""
[Input: logits (N, 1, H, W) float, pre-sigmoid; targets (N, 1, H, W) float in {0, 1}]
        │
        ▼
[sigmoid(logits) ──► soft Dice coefficient over all pixels per sample]
        │
        ▼
[Output: scalar loss = 1 - mean(Dice coefficient), differentiable w.r.t. logits]
"""

import torch


def dice_loss(logits, targets, eps=1e-6):
    """Compute the soft Dice loss between predicted and target masks.

    Segmentation-specific (not reused by the classifier or fusion head),
    per the Phase 1 spec's module-boundary decision that keeps loss
    functions like this scoped to the segmentation area. `normal`-class
    images must never reach this function: `src.data.segmentation_dataset.
    AdapterSegmentationDataset` excludes them before batching, so this
    function has no `normal`-specific logic of its own.

    Args:
        logits (torch.Tensor): Shape (N, 1, H, W), pre-sigmoid U-Net
            output.
        targets (torch.Tensor): Shape (N, 1, H, W), values in {0, 1},
            the (resized) merged lesion mask.
        eps (float): Smoothing term avoiding division by zero when a
            sample's mask and prediction are both all-zero.

    Returns:
        torch.Tensor: Scalar loss, `1 - mean_over_batch(dice_coefficient)`,
        in [0, 1]; differentiable with respect to `logits`.

    Raises:
        ValueError: If `logits` and `targets` have mismatched shapes
            (propagated from the elementwise ops below).
    """
    probs = torch.sigmoid(logits)
    probs_flat = probs.flatten(start_dim=1)
    targets_flat = targets.flatten(start_dim=1)

    intersection = (probs_flat * targets_flat).sum(dim=1)
    union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice_coefficient = (2 * intersection + eps) / (union + eps)

    return 1 - dice_coefficient.mean()
