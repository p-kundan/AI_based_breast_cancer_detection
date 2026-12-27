"""
[Input: labels (list[str], len N), classes (list[str], len C)]
        │
        ▼
[count each class, weight_c = N / (C * count_c)]
        │
        ▼
[Output: dict[str, float], one inverse-class-frequency weight per class]
"""

from collections import Counter


def inverse_class_frequency_weights(labels, classes):
    """Compute inverse-class-frequency loss weights.

    Counters the imbalanced class distribution (e.g. BUSI's 437/210/133
    benign/malignant/normal split) without duplicating any images, per
    the Phase 1 spec's weighted-cross-entropy decision.

    Args:
        labels (list[str]): Length N class label for every training
            sample (e.g. every sample's .label from the Dataset Adapter).
        classes (list[str]): Length C class names to compute a weight for.

    Returns:
        dict[str, float]: One weight per class in `classes`, equal to
        `len(labels) / (len(classes) * count_of_that_class)`. Rarer
        classes receive a larger weight.
    """
    counts = Counter(labels)
    total = len(labels)
    num_classes = len(classes)
    return {
        class_name: total / (num_classes * counts[class_name])
        for class_name in classes
    }
