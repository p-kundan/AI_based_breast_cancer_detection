import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.train import _recall_then_macro_f1, run_training


def _make_manifest(tmp_path, per_class=6):
    from src.data.busi_adapter import load_busi_dataset, save_manifest

    raw_dir = tmp_path / "raw"
    for label, has_mask in (("benign", True), ("malignant", True), ("normal", False)):
        class_dir = raw_dir / label
        class_dir.mkdir(parents=True)
        for i in range(1, per_class + 1):
            rng = np.random.RandomState(hash((label, i)) % (2**32))
            image = rng.randint(0, 256, size=(16, 16), dtype=np.uint8)
            Image.fromarray(image).save(class_dir / f"{label} ({i}).png")
            if has_mask:
                mask = np.zeros((16, 16), dtype=np.uint8)
                mask[4:10, 4:10] = 255
                Image.fromarray(mask).save(class_dir / f"{label} ({i})_mask.png")

    samples = load_busi_dataset(raw_dir, seed=42)
    return save_manifest(samples, tmp_path / "processed")


def _base_config(tmp_path):
    return {
        "seed": 42,
        "data": {"image_size": [16, 16]},
        "model": {
            "backbone": "resnet18",
            "pretrained": False,
            "classes": ["benign", "malignant", "normal"],
        },
        "training": {
            "epochs": 1,
            "learning_rate": 1e-3,
            "batch_size": 4,
            "checkpoint_dir": str(tmp_path / "models" / "classifier"),
        },
        "segmentation": {
            "lesion_classes": ["benign", "malignant"],
            "unet_channels": [4, 8],
            "unet_strides": [2],
            "epochs": 1,
            "learning_rate": 1e-3,
            "batch_size": 4,
            "checkpoint_dir": str(tmp_path / "models" / "segmentation"),
        },
        "radiomics": {
            "params_file": "config/busi_radiomics_params.yaml",
        },
        "fusion": {
            "classes": ["benign", "malignant"],
            "hidden_dim": 8,
            "epochs": 1,
            "learning_rate": 1e-3,
            "batch_size": 4,
            "checkpoint_dir": str(tmp_path / "models" / "fusion"),
        },
    }


def test_classifier_training_writes_checkpoint_and_history(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)

    result = run_training(
        config,
        manifest_path,
        model="classifier",
        device="cpu",
        log_dir=tmp_path / "logs",
        report_dir=tmp_path / "reports",
    )

    assert (tmp_path / "models" / "classifier" / "best.pt").exists()
    assert len(result["classifier"]) == 1
    assert (tmp_path / "logs" / "classifier_history.json").exists()
    assert (tmp_path / "reports" / "classifier_training_curve.png").exists()


def test_segmentation_training_writes_checkpoint_and_history(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)

    result = run_training(
        config,
        manifest_path,
        model="segmentation",
        device="cpu",
        log_dir=tmp_path / "logs",
        report_dir=tmp_path / "reports",
    )

    assert (tmp_path / "models" / "segmentation" / "best.pt").exists()
    assert len(result["segmentation"]) == 1


def test_fusion_training_requires_a_trained_classifier_checkpoint(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)

    run_training(
        config, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    result = run_training(
        config, manifest_path, model="fusion", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )

    assert (tmp_path / "models" / "fusion" / "best.pt").exists()
    assert len(result["fusion"]) == 1


def test_all_trains_classifier_segmentation_and_fusion_in_order(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)

    result = run_training(
        config, manifest_path, model="all", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )

    assert set(result.keys()) == {"classifier", "segmentation", "fusion"}
    for name in ("classifier", "segmentation", "fusion"):
        assert (tmp_path / "models" / name / "best.pt").exists()


def test_same_seed_reproduces_identical_classifier_weights(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config_a = _base_config(tmp_path)
    config_a["training"]["checkpoint_dir"] = str(tmp_path / "models_a")
    config_b = _base_config(tmp_path)
    config_b["training"]["checkpoint_dir"] = str(tmp_path / "models_b")

    run_training(
        config_a, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs_a", report_dir=tmp_path / "reports_a",
    )
    run_training(
        config_b, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs_b", report_dir=tmp_path / "reports_b",
    )

    state_a = torch.load(tmp_path / "models_a" / "best.pt")
    state_b = torch.load(tmp_path / "models_b" / "best.pt")
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key])


def test_recall_then_macro_f1_breaks_ties_in_recall_by_macro_f1():
    classes = ["benign", "malignant"]
    score = _recall_then_macro_f1(classes)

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
    classes = ["benign", "malignant"]
    score = _recall_then_macro_f1(classes, min_recall=0.5)

    # Misses every malignant case (recall 0.0, below the floor) even
    # though it gets every benign case right.
    below_floor = score(["benign", "malignant"], ["benign", "benign"])
    # Clears the floor (recall 1.0) despite a much worse macro-F1 than
    # the epoch above.
    above_floor = score(["benign", "malignant"], ["malignant", "malignant"])

    assert above_floor > below_floor


def test_recall_then_macro_f1_lets_a_well_calibrated_epoch_beat_a_degenerate_perfect_recall_one():
    classes = ["benign", "malignant"]
    score = _recall_then_macro_f1(classes, min_recall=0.5)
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
