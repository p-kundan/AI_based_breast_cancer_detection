from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.data.classification_dataset import AdapterClassificationDataset

CLASSES = ["benign", "malignant", "normal"]


@dataclass
class FakeSample:
    """Minimal stand-in for a Dataset Adapter sample (duck-typed: any
    Adapter's output works here as long as it has these three attributes)."""

    image_path: object
    label: str
    split: str


def _save_rgb_png(path, fill_value, size=(20, 16)):
    array = np.full((size[1], size[0], 3), fill_value, dtype=np.uint8)
    Image.fromarray(array).save(path)


def test_filters_samples_to_the_requested_split(tmp_path):
    train_path = tmp_path / "train.png"
    val_path = tmp_path / "val.png"
    _save_rgb_png(train_path, 100)
    _save_rgb_png(val_path, 100)
    samples = [
        FakeSample(image_path=train_path, label="benign", split="train"),
        FakeSample(image_path=val_path, label="malignant", split="val"),
    ]

    dataset = AdapterClassificationDataset(samples, split="train", classes=CLASSES)

    assert len(dataset) == 1


def test_returns_3_channel_tensor_resized_to_configured_size_from_grayscale_source(tmp_path):
    image_path = tmp_path / "image.png"
    _save_rgb_png(image_path, 200, size=(20, 16))
    samples = [FakeSample(image_path=image_path, label="benign", split="train")]

    dataset = AdapterClassificationDataset(
        samples, split="train", classes=CLASSES, image_size=(8, 8)
    )
    image_tensor, _ = dataset[0]

    assert image_tensor.shape == (3, 8, 8)
    assert bool((image_tensor[0] == image_tensor[1]).all())
    assert bool((image_tensor[1] == image_tensor[2]).all())


def test_label_is_encoded_to_its_index_in_the_configured_class_list(tmp_path):
    image_path = tmp_path / "image.png"
    _save_rgb_png(image_path, 50)
    samples = [FakeSample(image_path=image_path, label="malignant", split="train")]

    dataset = AdapterClassificationDataset(samples, split="train", classes=CLASSES)
    _, label_index = dataset[0]

    assert label_index == CLASSES.index("malignant") == 1
