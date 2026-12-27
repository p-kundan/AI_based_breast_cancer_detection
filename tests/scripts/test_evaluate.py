import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.evaluate import run_evaluation
from scripts.train import run_training
from tests.scripts.test_train import _base_config, _make_manifest


def test_classifier_evaluation_writes_report_and_confusion_matrix_plot(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)
    run_training(
        config, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    checkpoint = Path(config["training"]["checkpoint_dir"]) / "best.pt"

    report = run_evaluation(
        config, manifest_path, model="classifier", checkpoint=checkpoint,
        device="cpu", report_dir=tmp_path / "reports",
    )

    assert set(report.keys()) == {
        "confusion_matrix", "sensitivity_specificity", "auc", "macro_f1",
    }
    assert (tmp_path / "reports" / "classifier_confusion_matrix.png").exists()
    assert (tmp_path / "reports" / "classifier_eval_report.json").exists()


def test_segmentation_evaluation_reports_mean_dice_and_writes_overlay(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)
    run_training(
        config, manifest_path, model="segmentation", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    checkpoint = Path(config["segmentation"]["checkpoint_dir"]) / "best.pt"

    report = run_evaluation(
        config, manifest_path, model="segmentation", checkpoint=checkpoint,
        device="cpu", report_dir=tmp_path / "reports",
    )

    assert "mean_dice" in report
    assert 0.0 <= report["mean_dice"] <= 1.0
    assert (tmp_path / "reports" / "segmentation_overlays.png").exists()


def test_fusion_evaluation_writes_report(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)
    run_training(
        config, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    run_training(
        config, manifest_path, model="fusion", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    checkpoint = Path(config["fusion"]["checkpoint_dir"]) / "best.pt"

    report = run_evaluation(
        config, manifest_path, model="fusion", checkpoint=checkpoint,
        device="cpu", report_dir=tmp_path / "reports",
    )

    assert set(report.keys()) == {
        "confusion_matrix", "sensitivity_specificity", "auc", "macro_f1",
    }
    assert (tmp_path / "reports" / "fusion_confusion_matrix.png").exists()
