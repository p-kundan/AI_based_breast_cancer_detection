import numpy as np

from src.evaluation.metrics import (
    classification_report,
    macro_f1_score,
    malignant_recall,
    multiclass_auc,
    sensitivity_specificity,
)

LABELS = ["benign", "malignant", "normal"]

# Confusion matrix for this fixture, rows=true cols=pred, order [benign, malignant, normal]:
#   [[1, 1, 0],
#    [0, 2, 0],
#    [1, 0, 2]]
Y_TRUE = ["benign", "benign", "malignant", "malignant", "normal", "normal", "normal"]
Y_PRED = ["benign", "malignant", "malignant", "malignant", "normal", "benign", "normal"]


def test_sensitivity_specificity_matches_hand_computed_confusion_matrix():
    result = sensitivity_specificity(Y_TRUE, Y_PRED, LABELS)

    assert result["benign"]["sensitivity"] == 0.5
    assert result["malignant"]["sensitivity"] == 1.0
    assert result["normal"]["sensitivity"] == 2 / 3

    assert result["benign"]["specificity"] == 0.8
    assert result["malignant"]["specificity"] == 0.8
    assert result["normal"]["specificity"] == 1.0


def test_macro_f1_score_matches_hand_computed_value():
    # Per-class F1: benign=0.5, malignant=0.8, normal=0.8 -> macro = 0.7
    assert abs(macro_f1_score(Y_TRUE, Y_PRED, LABELS) - 0.7) < 1e-9


def test_malignant_recall_matches_sensitivity_for_malignant_class():
    assert malignant_recall(Y_TRUE, Y_PRED) == 1.0


def test_multiclass_auc_matches_hand_computed_pair_counts():
    y_true = ["benign", "benign", "malignant", "malignant", "normal"]
    y_probs = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.4, 0.5, 0.1],
            [0.2, 0.6, 0.2],
            [0.3, 0.4, 0.3],
            [0.1, 0.2, 0.7],
        ]
    )

    result = multiclass_auc(y_true, y_probs, LABELS)

    assert result["benign"] == 1.0
    assert abs(result["malignant"] - 5 / 6) < 1e-9
    assert result["normal"] == 1.0


def test_classification_report_bundles_confusion_matrix_sensitivity_specificity_and_auc():
    y_true = ["benign", "benign", "malignant", "malignant", "normal"]
    y_pred = ["benign", "malignant", "malignant", "malignant", "normal"]
    y_probs = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.4, 0.5, 0.1],
            [0.2, 0.6, 0.2],
            [0.3, 0.4, 0.3],
            [0.1, 0.2, 0.7],
        ]
    )

    report = classification_report(y_true, y_pred, y_probs, LABELS)

    assert report["confusion_matrix"].tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert report["sensitivity_specificity"]["malignant"]["sensitivity"] == 1.0
    assert abs(report["auc"]["malignant"] - 5 / 6) < 1e-9
    assert report["macro_f1"] > 0
