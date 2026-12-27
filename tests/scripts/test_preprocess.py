import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.preprocess import run_preprocess


def _make_raw_dir(tmp_path):
    raw_dir = tmp_path / "raw"
    for label, count in (("benign", 4), ("malignant", 4), ("normal", 4)):
        class_dir = raw_dir / label
        class_dir.mkdir(parents=True)
        for i in range(1, count + 1):
            rng = np.random.RandomState(hash((label, i)) % (2**32))
            image = rng.randint(0, 256, size=(10, 10), dtype=np.uint8)
            Image.fromarray(image).save(class_dir / f"{label} ({i}).png")
            if label != "normal":
                mask = np.zeros((10, 10), dtype=np.uint8)
                mask[2:5, 2:5] = 255
                Image.fromarray(mask).save(class_dir / f"{label} ({i})_mask.png")
    return raw_dir


def _config(raw_dir):
    return {
        "seed": 42,
        "data": {"raw_dir": str(raw_dir), "dataset_id": "unused/unused"},
    }


def test_writes_manifest_with_one_row_per_image(tmp_path):
    raw_dir = _make_raw_dir(tmp_path)

    manifest_path = run_preprocess(_config(raw_dir), output_dir=tmp_path / "processed")

    assert manifest_path.exists()
    rows = manifest_path.read_text().strip().splitlines()
    assert len(rows) == 1 + 12  # header + 12 images


def test_normal_class_masks_are_persisted_as_all_zero(tmp_path):
    raw_dir = _make_raw_dir(tmp_path)

    manifest_path = run_preprocess(_config(raw_dir), output_dir=tmp_path / "processed")

    from src.data.busi_adapter import load_manifest

    samples = load_manifest(manifest_path)
    normal_sample = next(s for s in samples if s.label == "normal")
    assert np.all(normal_sample.mask == 0)
