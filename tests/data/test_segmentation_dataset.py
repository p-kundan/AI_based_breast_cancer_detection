from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.data.segmentation_dataset import AdapterSegmentationDataset


@dataclass
class FakeSample:
    """Minimal stand-in for a Dataset Adapter sample (duck-typed: any
    Adapter's output works here as long as it has these four attributes)."""

    image_path: object
    mask: np.ndarray
    label: str
    split: str


def _save_grayscale_png(path, array):
    Image.fromarray(array).save(path)


def test_excludes_normal_class_images_even_when_split_matches(tmp_path):
    benign_path = tmp_path / "benign.png"
    normal_path = tmp_path / "normal.png"
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    _save_grayscale_png(benign_path, image)
    _save_grayscale_png(normal_path, image)
    samples = [
        FakeSample(image_path=benign_path, mask=mask, label="benign", split="train"),
        FakeSample(image_path=normal_path, mask=mask, label="normal", split="train"),
    ]

    dataset = AdapterSegmentationDataset(samples, split="train")

    assert len(dataset) == 1


def test_filters_samples_to_the_requested_split(tmp_path):
    train_path = tmp_path / "train.png"
    val_path = tmp_path / "val.png"
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    _save_grayscale_png(train_path, image)
    _save_grayscale_png(val_path, image)
    samples = [
        FakeSample(image_path=train_path, mask=mask, label="benign", split="train"),
        FakeSample(image_path=val_path, mask=mask, label="malignant", split="val"),
    ]

    dataset = AdapterSegmentationDataset(samples, split="train")

    assert len(dataset) == 1


def test_returns_image_and_mask_tensors_resized_to_configured_size(tmp_path):
    image_path = tmp_path / "image.png"
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[7:10, 7:10] = 255
    _save_grayscale_png(image_path, image)
    samples = [
        FakeSample(image_path=image_path, mask=mask, label="malignant", split="train")
    ]

    dataset = AdapterSegmentationDataset(samples, split="train", image_size=(8, 8))
    image_tensor, mask_tensor = dataset[0]

    assert image_tensor.shape == (1, 8, 8)
    assert mask_tensor.shape == (1, 8, 8)


def test_mask_resizing_uses_nearest_neighbor_and_stays_binary(tmp_path):
    image_path = tmp_path / "image.png"
    image = np.zeros((4, 4), dtype=np.uint8)
    image[:, 2:] = 255
    mask = image.copy()
    _save_grayscale_png(image_path, image)
    samples = [
        FakeSample(image_path=image_path, mask=mask, label="benign", split="train")
    ]

    dataset = AdapterSegmentationDataset(samples, split="train", image_size=(8, 8))
    _, mask_tensor = dataset[0]

    assert set(mask_tensor.unique().tolist()).issubset({0.0, 1.0})
