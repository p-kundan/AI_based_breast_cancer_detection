import numpy as np

from src.evaluation.metrics import (
    classification_report,
    macro_f1_score,
    malignant_recall,
    multiclass_auc,
    recall_then_macro_f1,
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


def test_recall_then_macro_f1_breaks_ties_in_recall_by_macro_f1():
    labels = ["benign", "malignant"]
    score = recall_then_macro_f1(labels)

    # Both predictions give malignant recall 1.0 (the single malignant
    # sample is always caught), but the second has far fewer false
    # positives on benign, so a much higher macro-F1.
    degenerate_score = score(
        ["benign", "benign", "malignant"], ["malignant", "malignant", "malignant"]
    )
    accurate_score = score(
        ["benign", "benign", "malignant"], ["benign", "benign", "malignant"]
    )

    assert accurate_score > degenerate_score


def test_recall_then_macro_f1_treats_a_recall_below_the_floor_as_worse_than_any_epoch_above_it():
    labels = ["benign", "malignant"]
    score = recall_then_macro_f1(labels, min_recall=0.5)

    # Misses every malignant case (recall 0.0, below the floor) even
    # though it gets every benign case right.
    below_floor = score(["benign", "malignant"], ["benign", "benign"])
    # Clears the floor (recall 1.0) despite a much worse macro-F1 than
    # the epoch above.
    above_floor = score(["benign", "malignant"], ["malignant", "malignant"])

    assert above_floor > below_floor


def test_recall_then_macro_f1_lets_a_well_calibrated_epoch_beat_a_degenerate_perfect_recall_one():
    labels = ["benign", "malignant"]
    score = recall_then_macro_f1(labels, min_recall=0.5)
    y_true = ["benign"] * 6 + ["malignant"] * 2

    # Predicts malignant for almost everything: trivial recall 1.0, but
    # a very poor macro-F1 from the wave of false positives on benign.
    degenerate = score(y_true, ["malignant"] * 8)
    # Realistic, well-calibrated predictions: only catches half the
    # malignant cases (recall 0.5, clears the floor but is nowhere near
    # 1.0) while getting every benign case right, for a far better
    # macro-F1 overall.
    well_calibrated = score(
        y_true, ["benign"] * 6 + ["malignant", "benign"]
    )

    assert well_calibrated > degenerate
