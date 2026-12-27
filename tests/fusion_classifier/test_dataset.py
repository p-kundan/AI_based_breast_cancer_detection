from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from src.fusion_classifier.dataset import build_fusion_features
from src.models.classifier import build_resnet18_classifier

EMBEDDING_DIM = 512  # ResNet18 avgpool output channels


@dataclass
class FakeSample:
    """Minimal stand-in for a Dataset Adapter sample (duck-typed: any
    Adapter's output works here as long as it has these four attributes)."""

    image_path: object
    mask: np.ndarray
    label: str
    split: str


class FakeExtractor:
    """Returns a fixed-length feature vector, recording calls instead of
    running real PyRadiomics extraction."""

    def __init__(self, feature_names=("feature_a", "feature_b")):
        self.feature_names = feature_names
        self.calls = []

    def extract(self, image, mask):
        self.calls.append((image, mask))
        return {name: float(index + 1) for index, name in enumerate(self.feature_names)}


def _save_grayscale_png(path, size=16):
    array = np.zeros((size, size), dtype=np.uint8)
    Image.fromarray(array).save(path)


def _lesion_mask(size=16):
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    return mask


def test_skips_normal_class_images_entirely(tmp_path):
    benign_path = tmp_path / "benign.png"
    normal_path = tmp_path / "normal.png"
    _save_grayscale_png(benign_path)
    _save_grayscale_png(normal_path)
    samples = [
        FakeSample(image_path=benign_path, mask=_lesion_mask(), label="benign", split="train"),
        FakeSample(
            image_path=normal_path,
            mask=np.zeros((16, 16), dtype=np.uint8),
            label="normal",
            split="train",
        ),
    ]
    classifier = build_resnet18_classifier(num_classes=3, pretrained=False)
    extractor = FakeExtractor()

    X, y, feature_names = build_fusion_features(classifier, extractor, samples)

    assert X.shape[0] == 1
    assert y.shape[0] == 1
    assert len(extractor.calls) == 1


def test_feature_vector_concatenates_embedding_and_radiomics_features(tmp_path):
    malignant_path = tmp_path / "malignant.png"
    _save_grayscale_png(malignant_path)
    samples = [
        FakeSample(
            image_path=malignant_path, mask=_lesion_mask(), label="malignant", split="test"
        )
    ]
    classifier = build_resnet18_classifier(num_classes=3, pretrained=False)
    extractor = FakeExtractor(feature_names=("feature_a", "feature_b", "feature_c"))

    X, y, feature_names = build_fusion_features(classifier, extractor, samples)

    assert feature_names == ["feature_a", "feature_b", "feature_c"]
    assert X.shape == (1, EMBEDDING_DIM + 3)
    assert torch.equal(X[0, EMBEDDING_DIM:], torch.tensor([1.0, 2.0, 3.0]))


def test_labels_are_indices_into_the_classes_argument(tmp_path):
    benign_path = tmp_path / "benign.png"
    malignant_path = tmp_path / "malignant.png"
    _save_grayscale_png(benign_path)
    _save_grayscale_png(malignant_path)
    samples = [
        FakeSample(image_path=benign_path, mask=_lesion_mask(), label="benign", split="train"),
        FakeSample(
            image_path=malignant_path, mask=_lesion_mask(), label="malignant", split="train"
        ),
    ]
    classifier = build_resnet18_classifier(num_classes=3, pretrained=False)
    extractor = FakeExtractor()

    X, y, _ = build_fusion_features(
        classifier, extractor, samples, classes=("benign", "malignant")
    )

    assert y.tolist() == [0, 1]


def test_no_lesion_samples_returns_empty_tensors(tmp_path):
    normal_path = tmp_path / "normal.png"
    _save_grayscale_png(normal_path)
    samples = [
        FakeSample(
            image_path=normal_path,
            mask=np.zeros((16, 16), dtype=np.uint8),
            label="normal",
            split="train",
        )
    ]
    classifier = build_resnet18_classifier(num_classes=3, pretrained=False)
    extractor = FakeExtractor()

    X, y, feature_names = build_fusion_features(classifier, extractor, samples)

    assert X.shape == (0, 0)
    assert y.shape == (0,)
    assert feature_names == []
