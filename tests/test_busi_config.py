from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "busi_config.yaml"


def test_busi_config_declares_the_keys_later_tickets_depend_on():
    config = yaml.safe_load(CONFIG_PATH.read_text())

    assert config["seed"] == 42
    assert config["data"]["image_size"] == [224, 224]
    assert config["data"]["split_ratios"] == {"train": 0.70, "val": 0.15, "test": 0.15}
    assert "backbone" in config["model"]
    assert "loss_weighting" in config["training"]
    assert "feature_classes" in config["radiomics"]
    assert config["segmentation"]["lesion_classes"] == ["benign", "malignant"]
    assert config["fusion"]["classes"] == ["benign", "malignant"]


def test_busi_config_does_not_overwrite_the_existing_global_config():
    global_config_path = CONFIG_PATH.parent / "config.yaml"
    global_config = yaml.safe_load(global_config_path.read_text())

    assert global_config["data"]["dataset_name"] == "CBIS-DDSM"
