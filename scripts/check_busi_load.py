"""
[Input: data/raw/Dataset_BUSI_with_GT/<label>/...png] ──► [load_busi_dataset] ──► [print sample count + split counts]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.busi_adapter import load_busi_dataset


def check_busi_load(raw_dir):
    """Load the BUSI dataset and report how many samples landed in each split.

    Args:
        raw_dir (str | pathlib.Path): Root directory with one subfolder per
            class, as expected by load_busi_dataset.

    Returns:
        list[src.data.busi_adapter.BusiSample]: The loaded samples.

    Raises:
        FileNotFoundError: If raw_dir does not exist.
    """
    samples = load_busi_dataset(raw_dir)
    print(f"Loaded {len(samples)} samples from {raw_dir}")
    for split in ("train", "val", "test"):
        print(f"  {split}: {sum(1 for s in samples if s.split == split)}")
    return samples


print(f" total samples: {len(check_busi_load('data/raw/Dataset_BUSI_with_GT'))}")



if __name__ == "__main__":
    check_busi_load("data/raw/Dataset_BUSI_with_GT")
