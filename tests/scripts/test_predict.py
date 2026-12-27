import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.predict import run_prediction
from scripts.train import run_training
from tests.scripts.test_train import _base_config, _make_manifest


def test_predicts_a_label_and_probabilities_for_one_image(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)
    run_training(
        config, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    checkpoint = Path(config["training"]["checkpoint_dir"]) / "best.pt"

    image_path = tmp_path / "query.png"
    Image.fromarray(np.random.RandomState(0).randint(0, 256, (16, 16), dtype=np.uint8)).save(image_path)

    result = run_prediction(config, image_path, checkpoint=checkpoint, device="cpu")

    assert result["predicted_label"] in config["model"]["classes"]
    assert set(result["probabilities"].keys()) == set(config["model"]["classes"])
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-4


def test_gradcam_overlay_is_written_when_requested(tmp_path):
    manifest_path = _make_manifest(tmp_path)
    config = _base_config(tmp_path)
    config["model"]["gradcam_target_layer"] = "layer4"
    run_training(
        config, manifest_path, model="classifier", device="cpu",
        log_dir=tmp_path / "logs", report_dir=tmp_path / "reports",
    )
    checkpoint = Path(config["training"]["checkpoint_dir"]) / "best.pt"

    image_path = tmp_path / "query.png"
    Image.fromarray(np.random.RandomState(1).randint(0, 256, (16, 16), dtype=np.uint8)).save(image_path)

    result = run_prediction(
        config, image_path, checkpoint=checkpoint, device="cpu",
        gradcam=True, output_dir=tmp_path / "predictions",
    )

    assert Path(result["gradcam_path"]).exists()
