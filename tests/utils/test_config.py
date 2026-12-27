from src.utils.config import load_yaml_config


def test_loads_a_yaml_file_into_a_dict(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 42\ndata:\n  image_size: [224, 224]\n")

    config = load_yaml_config(config_path)

    assert config == {"seed": 42, "data": {"image_size": [224, 224]}}
