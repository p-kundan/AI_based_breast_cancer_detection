"""
[Input: labels (list[str], len N), classes (list[str], len C)]
        │
        ▼
[count each class, weight_c = N / (C * count_c)]
        │
        ▼
[dict[str, float] weights] ──► [ordered by classes ──► torch.Tensor (C,)]
        │
        ▼
[Output: torch.nn.CrossEntropyLoss(weight=that tensor)]
"""

from collections import Counter

import torch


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


def build_class_weighted_cross_entropy(labels, classes):
    """Build a CrossEntropyLoss weighted by inverse class frequency.

    Assembles `inverse_class_frequency_weights`'s per-class weights into
    the actual weighted loss the Phase 1 classifier trains with, per the
    spec's "weighted cross-entropy loss using inverse class frequency"
    decision — counters class imbalance via the loss function alone,
    never by duplicating minority-class samples.

    Args:
        labels (list[str]): Length N class label for every training
            sample (e.g. every sample's .label from the Dataset Adapter).
        classes (list[str]): Length C class names, fixing the weight
            tensor's order to match the classifier's logit order.

    Returns:
        torch.nn.CrossEntropyLoss: Constructed with `weight` set to a
        (C,) float tensor, ordered to match `classes`.
    """
    weights = inverse_class_frequency_weights(labels, classes)
    weight_tensor = torch.tensor(
        [weights[class_name] for class_name in classes], dtype=torch.float32
    )
    return torch.nn.CrossEntropyLoss(weight=weight_tensor)
