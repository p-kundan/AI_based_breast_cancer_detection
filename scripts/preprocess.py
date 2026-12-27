"""
[Input: config/busi_config.yaml]
        │
        ▼
[resolve_raw_data_dir: Kaggle-native path, else kagglehub fallback]
        │
        ▼
[load_busi_dataset: mask merging + Duplicate-Aware Split (Ticket 01)]
        │
        ▼
[save_manifest ──► data/processed/busi/manifest.csv +
                    data/processed/busi/masks/<label>/*.png]
        │
        ▼
[Output: printed per-split, per-label sample counts]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.busi_adapter import load_busi_dataset, save_manifest
from src.data.busi_paths import resolve_raw_data_dir
from src.utils.config import load_yaml_config

DEFAULT_OUTPUT_DIR = Path("data/processed/busi")


def run_preprocess(config, output_dir=None):
    """Resolve, load, and cache the BUSI Dataset Adapter's split-assigned
    samples.

    Args:
        config (dict): Parsed BUSI config (e.g. from config/busi_config.
            yaml), providing `data.raw_dir`, `data.dataset_id`, and `seed`.
        output_dir (str | pathlib.Path | None): Directory the manifest and
            merged masks are written to; defaults to data/processed/busi.

    Returns:
        pathlib.Path: The written manifest.csv path.

    Raises:
        FileNotFoundError: If the raw dataset cannot be resolved (no
            native path and no working kagglehub fallback).
    """
    raw_dir = resolve_raw_data_dir(
        config["data"]["raw_dir"], dataset_id=config["data"]["dataset_id"]
    )
    samples = load_busi_dataset(raw_dir, seed=config["seed"])
    manifest_path = save_manifest(samples, output_dir or DEFAULT_OUTPUT_DIR)

    print(f"Loaded {len(samples)} samples from {raw_dir}")
    for split in ("train", "val", "test"):
        counts = Counter(s.label for s in samples if s.split == split)
        print(f"  {split}: {dict(counts)}")
    print(f"Manifest written to {manifest_path}")

    return manifest_path


def main():
    """CLI entry point: parse args, load the BUSI config, and preprocess.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Preprocess the BUSI dataset.")
    parser.add_argument("--config", default="config/busi_config.yaml")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    run_preprocess(config, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
