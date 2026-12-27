from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.unet import build_unet_segmentation_model
from src.segmentation.training import train_unet


def _tiny_loader(num_samples):
    images = torch.rand(num_samples, 1, 16, 16)
    masks = (torch.rand(num_samples, 1, 16, 16) > 0.5).float()
    return DataLoader(TensorDataset(images, masks), batch_size=2)


def test_exactly_one_epoch_is_marked_best(tmp_path):
    model = build_unet_segmentation_model(
        channels=(4, 8), strides=(2,), seed=42
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = train_unet(
        model,
        train_loader=_tiny_loader(4),
        val_loader=_tiny_loader(2),
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
        epochs=3,
    )

    assert len(history) == 3
    assert sum(record["is_best"] for record in history) == 1


def test_best_checkpoint_file_is_written(tmp_path):
    model = build_unet_segmentation_model(
        channels=(4, 8), strides=(2,), seed=42
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    train_unet(
        model,
        train_loader=_tiny_loader(4),
        val_loader=_tiny_loader(2),
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
        epochs=2,
    )

    assert (Path(tmp_path) / "best.pt").exists()


def test_each_record_reports_epoch_index_and_val_dice(tmp_path):
    model = build_unet_segmentation_model(
        channels=(4, 8), strides=(2,), seed=42
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = train_unet(
        model,
        train_loader=_tiny_loader(4),
        val_loader=_tiny_loader(2),
        optimizer=optimizer,
        checkpoint_dir=tmp_path,
        epochs=2,
    )

    assert [record["epoch"] for record in history] == [0, 1]
    assert all(isinstance(record["val_dice"], float) for record in history)
