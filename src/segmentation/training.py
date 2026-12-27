"""
[Input: model, train_loader, val_loader (yield (image, mask) pairs),
        optimizer, checkpoint_dir, epochs, device, seed]
        │
        ▼
[per epoch: train one pass over train_loader with dice_loss (forward/backward/step)]
        │
        ▼
[evaluate: mean Dice score over val_loader, no grad]
        │
        ▼
[new best val_dice ──► torch.save(model.state_dict(), checkpoint_dir/"best.pt")]
        │
        ▼
[Output: history (list[dict]), one record per epoch: epoch, val_dice, is_best]
"""

from pathlib import Path

import torch

from src.segmentation.losses import dice_loss


def train_unet(
    model,
    train_loader,
    val_loader,
    optimizer,
    checkpoint_dir,
    epochs,
    device="cpu",
    seed=42,
):
    """Train a U-Net segmentation model with Dice-loss checkpoint selection.

    Segmentation-specific training orchestration, kept scoped to this area
    rather than forced through `src.training.trainer.Trainer`: that
    class's checkpoint-selection machinery is classification-shaped
    (argmax over label strings, macro-F1), which doesn't fit a continuous
    Dice score, per the Phase 1 spec's module-boundary decision that
    segmentation-specific logic (Dice loss, mask post-processing) stays
    scoped to its own area.

    Args:
        model (torch.nn.Module): U-Net to train, moved to `device`.
        train_loader (torch.utils.data.DataLoader): Yields (images, masks),
            each shape (N, 1, H, W).
        val_loader (torch.utils.data.DataLoader): Yields (images, masks),
            each shape (N, 1, H, W).
        optimizer (torch.optim.Optimizer): Optimizer for `model`'s
            parameters.
        checkpoint_dir (str | pathlib.Path): Directory `best.pt` is
            written to; created (with parents) if it does not exist.
        epochs (int): Number of epochs to run.
        device (str): torch device string to move `model` and batches to.
        seed (int): Random seed governing training-time randomness (e.g.
            data shuffling); seeded once before the loop starts.

    Returns:
        list[dict]: One record per epoch: {"epoch": int, "val_dice": float,
        "is_best": bool}. "is_best" is True for exactly the epoch with the
        highest `val_dice` seen so far as of the end of training (the
        previous best is unmarked when overtaken), so at most one record
        is True overall.
    """
    torch.manual_seed(seed)
    model = model.to(device)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_dice = float("-inf")
    best_index = None

    for epoch in range(epochs):
        model.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = dice_loss(model(images), masks)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                val_losses.append(dice_loss(model(images), masks).item())
        val_dice = 1 - (sum(val_losses) / len(val_losses))

        history.append({"epoch": epoch, "val_dice": val_dice, "is_best": False})

        if val_dice > best_dice:
            if best_index is not None:
                history[best_index]["is_best"] = False
            best_dice = val_dice
            best_index = len(history) - 1
            history[best_index]["is_best"] = True
            torch.save(model.state_dict(), checkpoint_dir / "best.pt")

    return history
