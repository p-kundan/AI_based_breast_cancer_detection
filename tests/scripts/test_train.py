import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.train import run_training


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
