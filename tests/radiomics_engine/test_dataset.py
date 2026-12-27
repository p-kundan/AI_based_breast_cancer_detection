from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.radiomics_engine.dataset import extract_lesion_features


@dataclass
class FakeSample:
    """Minimal stand-in for a Dataset Adapter sample (duck-typed: any
    Adapter's output works here as long as it has these four attributes)."""

    image_path: object
    mask: np.ndarray
    label: str
    split: str


class FakeExtractor:
    """Records which (image, mask) pairs it was called with, instead of
    running real PyRadiomics extraction."""

    def __init__(self):
        self.calls = []

    def extract(self, image, mask):
        self.calls.append((image, mask))
        return {"fake_feature": float(mask.sum())}


def _save_grayscale_png(path, array):
    Image.fromarray(array).save(path)


def test_skips_normal_class_images_entirely(tmp_path):
    benign_path = tmp_path / "benign.png"
    normal_path = tmp_path / "normal.png"
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    _save_grayscale_png(benign_path, image)
    _save_grayscale_png(normal_path, image)
    samples = [
        FakeSample(image_path=benign_path, mask=mask, label="benign", split="train"),
        FakeSample(
            image_path=normal_path,
            mask=np.zeros((10, 10), dtype=np.uint8),
            label="normal",
            split="train",
        ),
    ]
    extractor = FakeExtractor()

    results = extract_lesion_features(extractor, samples)

    assert len(results) == 1
    assert results[0][0].label == "benign"
    assert len(extractor.calls) == 1


def test_returns_one_feature_dict_per_kept_sample(tmp_path):
    malignant_path = tmp_path / "malignant.png"
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[1:4, 1:4] = 255
    _save_grayscale_png(malignant_path, image)
    samples = [
        FakeSample(image_path=malignant_path, mask=mask, label="malignant", split="test")
    ]
    extractor = FakeExtractor()

    results = extract_lesion_features(extractor, samples)

    assert len(results) == 1
    sample, features = results[0]
    assert sample.label == "malignant"
    assert features == {"fake_feature": float(mask.sum())}
