"""
[Input: config_path (YAML file, e.g. config/busi_config.yaml)]
        │
        ▼
[yaml.safe_load]
        │
        ▼
[Output: dict, the parsed config]
"""

import yaml


def load_yaml_config(config_path):
    """Load a YAML config file, shared by every CLI script's `main()`.

    Args:
        config_path (str | pathlib.Path): Path to a YAML config file (e.g.
            config/busi_config.yaml).

    Returns:
        dict: The parsed config.

    Raises:
        FileNotFoundError: If config_path does not exist.
    """
    with open(config_path) as handle:
        return yaml.safe_load(handle)
