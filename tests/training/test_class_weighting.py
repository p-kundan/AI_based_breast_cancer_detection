import torch

from src.training.class_weighting import (
    build_class_weighted_cross_entropy,
    inverse_class_frequency_weights,
)


def test_inverse_class_frequency_weights_matches_hand_computed_values():
    # benign=4, malignant=2, normal=2, total=8, 3 classes:
    # weight_c = total / (num_classes * count_c)
    labels = ["benign"] * 4 + ["malignant"] * 2 + ["normal"] * 2
    classes = ["benign", "malignant", "normal"]

    weights = inverse_class_frequency_weights(labels, classes)

    assert weights == {
        "benign": 8 / (3 * 4),
        "malignant": 8 / (3 * 2),
        "normal": 8 / (3 * 2),
    }


def test_inverse_class_frequency_weights_is_higher_for_rarer_class():
    # 437/210/133 is BUSI's real-world benign/malignant/normal distribution.
    labels = ["benign"] * 437 + ["malignant"] * 210 + ["normal"] * 133
    classes = ["benign", "malignant", "normal"]

    weights = inverse_class_frequency_weights(labels, classes)

    assert weights["normal"] > weights["malignant"] > weights["benign"]


def test_build_class_weighted_cross_entropy_orders_weights_to_match_classes():
    # Same fixture as above: weight_c = total / (num_classes * count_c).
    labels = ["benign"] * 4 + ["malignant"] * 2 + ["normal"] * 2
    classes = ["benign", "malignant", "normal"]

    criterion = build_class_weighted_cross_entropy(labels, classes)

    assert isinstance(criterion, torch.nn.CrossEntropyLoss)
    expected = torch.tensor([8 / (3 * 4), 8 / (3 * 2), 8 / (3 * 2)])
    assert torch.allclose(criterion.weight, expected)


def test_build_class_weighted_cross_entropy_computes_weights_without_duplicating_samples():
    # 437/210/133 is BUSI's real-world distribution; the weighting counters
    # it via the loss function, never by duplicating minority-class images.
    labels = ["benign"] * 437 + ["malignant"] * 210 + ["normal"] * 133
    classes = ["benign", "malignant", "normal"]
    original_label_count = len(labels)

    criterion = build_class_weighted_cross_entropy(labels, classes)

    assert len(labels) == original_label_count
    weight_benign, weight_malignant, weight_normal = criterion.weight.tolist()
    assert weight_normal > weight_malignant > weight_benign
