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

    Per the clinical cost of a missed malignant case, this is the floor
    `recall_then_macro_f1` (below) builds checkpoint selection on.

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


def recall_then_macro_f1(labels, malignant_label="malignant", min_recall=0.5):
    """Build a checkpoint-selection metric: a malignant-recall floor,
    then macro-F1 among the epochs that clear it.

    Malignant recall alone has a ceiling effect: recall caps at 1.0, so
    once some epoch hits it — even a barely-trained one that gets there
    by predicting the minority class indiscriminately — a strict
    `score > best_score` comparison can never let a later, better-
    calibrated epoch replace it, because macro-F1 is never consulted.
    Making recall dominant by scaling it (e.g. `recall * 1000 +
    macro_f1`) does not fix this: a degenerate epoch that reaches the
    trivial `recall == 1.0` by predicting the minority class almost
    everywhere still outranks every later epoch, since real training
    naturally trades that trivial perfect recall for a lower, more
    realistic one as it learns to also get the majority class right —
    and under a dominant-recall scheme, any recall below 1.0 loses no
    matter how much better its macro-F1 is. That was observed on this
    project's own real training run: an early epoch's indiscriminate
    "mostly malignant" collapse got recall 1.0 and stayed "best" through
    many epochs of genuine learning that settled at a lower, but
    far-better-calibrated, recall.

    The fix is to stop treating recall as continuously dominant and use
    it as a floor instead: any epoch whose malignant recall is at least
    `min_recall` is "clinically acceptable", and among those, the one
    with the best macro-F1 wins outright, regardless of exactly how much
    higher another acceptable epoch's recall was. An epoch that does not
    clear the floor is ranked below every epoch that does, by its raw
    recall.

    Args:
        labels (list[str]): Class names, passed through to
            `macro_f1_score`.
        malignant_label (str): The label value identifying the malignant
            class, passed through to `malignant_recall`.
        min_recall (float): The malignant-recall floor an epoch must
            clear to be ranked by macro-F1 instead of by raw recall.

    Returns:
        Callable[[list[str], list[str]], float]: A checkpoint-selection
        metric function of (y_true, y_pred), e.g. for
        `src.training.trainer.Trainer`'s `checkpoint_metric_fn`.
    """

    def score(y_true, y_pred):
        recall = malignant_recall(y_true, y_pred, malignant_label=malignant_label)
        if recall < min_recall:
            return recall
        return 1.0 + macro_f1_score(y_true, y_pred, labels)

    return score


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
