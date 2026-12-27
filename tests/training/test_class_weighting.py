from src.training.class_weighting import inverse_class_frequency_weights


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
