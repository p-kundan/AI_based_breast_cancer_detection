"""
[Input: y_true, y_pred (list[str], len N), y_probs ((N, C) float, optional), labels (list[str], len C)]
        │
        ▼
[sklearn confusion_matrix / f1_score / roc_auc_score, computed per label]
        │
        ▼
[Output: per-label sensitivity/specificity/AUC dicts, macro-F1 float, or a
         combined classification_report dict bundling all of the above]
"""

import numpy as np
from sklearn.metrics import confusion_matrix as _sk_confusion_matrix
from sklearn.metrics import f1_score, roc_auc_score


def sensitivity_specificity(y_true, y_pred, labels):
    """Compute per-class sensitivity (recall) and specificity.

    Args:
        y_true (list[str]): Length N true class labels.
        y_pred (list[str]): Length N predicted class labels.
        labels (list[str]): Length C class names, fixing row/column order.

    Returns:
        dict[str, dict[str, float]]: One entry per label in `labels`, each
        mapping to {"sensitivity": float, "specificity": float}.
    """
    matrix = _sk_confusion_matrix(y_true, y_pred, labels=labels)
    total = matrix.sum()

    result = {}
    for index, label in enumerate(labels):
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = total - true_positive - false_negative - false_positive

        result[label] = {
            "sensitivity": true_positive / (true_positive + false_negative),
            "specificity": true_negative / (true_negative + false_positive),
        }
    return result


def macro_f1_score(y_true, y_pred, labels):
    """Compute the macro-averaged F1 score across classes.

    Args:
        y_true (list[str]): Length N true class labels.
        y_pred (list[str]): Length N predicted class labels.
        labels (list[str]): Length C class names.

    Returns:
        float: Unweighted mean of the per-class F1 scores.
    """
    return f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)


def malignant_recall(y_true, y_pred, malignant_label="malignant"):
    """Compute recall (sensitivity) for the malignant class alone.

    Used as the checkpoint-selection metric (ADR'd: malignant-class
    recall takes priority over macro-F1 per the clinical cost of a missed
    malignant case).

    Args:
        y_true (list[str]): Length N true class labels.
        y_pred (list[str]): Length N predicted class labels.
        malignant_label (str): The label value identifying the malignant
            class.

    Returns:
        float: True-positive rate for malignant_label.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    is_malignant = y_true == malignant_label
    return (y_pred[is_malignant] == malignant_label).sum() / is_malignant.sum()


def multiclass_auc(y_true, y_probs, labels):
    """Compute one-vs-rest AUC per class.

    Args:
        y_true (list[str]): Length N true class labels.
        y_probs (np.ndarray): Shape (N, C), predicted probability for each
            label in `labels`, column order matching `labels`.
        labels (list[str]): Length C class names.

    Returns:
        dict[str, float]: One-vs-rest ROC AUC per label.
    """
    y_true = np.asarray(y_true)
    result = {}
    for index, label in enumerate(labels):
        y_true_binary = (y_true == label).astype(int)
        result[label] = roc_auc_score(y_true_binary, y_probs[:, index])
    return result


def classification_report(y_true, y_pred, y_probs, labels):
    """Bundle the full Phase 1 classifier evaluation report.

    Args:
        y_true (list[str]): Length N true class labels.
        y_pred (list[str]): Length N predicted class labels.
        y_probs (np.ndarray): Shape (N, C), predicted class probabilities,
            column order matching `labels`.
        labels (list[str]): Length C class names.

    Returns:
        dict: {
            "confusion_matrix": np.ndarray, shape (C, C), rows=true,
                columns=predicted, order matching `labels`,
            "sensitivity_specificity": dict[str, dict[str, float]],
            "auc": dict[str, float],
            "macro_f1": float,
        }
    """
    return {
        "confusion_matrix": _sk_confusion_matrix(y_true, y_pred, labels=labels),
        "sensitivity_specificity": sensitivity_specificity(y_true, y_pred, labels),
        "auc": multiclass_auc(y_true, y_probs, labels),
        "macro_f1": macro_f1_score(y_true, y_pred, labels),
    }
