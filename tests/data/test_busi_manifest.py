import numpy as np
from PIL import Image

from src.data.busi_adapter import BusiSample, load_manifest, save_manifest


def _sample(tmp_path, name, label, split):
    image_path = tmp_path / f"{name}.png"
    Image.fromarray(np.zeros((5, 5), dtype=np.uint8)).save(image_path)
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:3, 1:3] = 255
    return BusiSample(image_path=image_path, mask=mask, label=label, split=split)


def test_round_trips_label_split_and_image_path(tmp_path):
    samples = [
        _sample(tmp_path, "a", "benign", "train"),
        _sample(tmp_path, "b", "malignant", "test"),
    ]

    manifest_path = save_manifest(samples, tmp_path / "processed")
    loaded = load_manifest(manifest_path)

    assert [s.label for s in loaded] == ["benign", "malignant"]
    assert [s.split for s in loaded] == ["train", "test"]
    assert [s.image_path for s in loaded] == [s.image_path for s in samples]


def test_round_trips_mask_pixels(tmp_path):
    samples = [_sample(tmp_path, "a", "benign", "train")]

    manifest_path = save_manifest(samples, tmp_path / "processed")
    loaded = load_manifest(manifest_path)

    assert np.array_equal(loaded[0].mask, samples[0].mask)


def test_writes_manifest_csv_and_one_mask_png_per_sample(tmp_path):
    samples = [_sample(tmp_path, "a", "benign", "train")]
    output_dir = tmp_path / "processed"

    manifest_path = save_manifest(samples, output_dir)

    assert manifest_path == output_dir / "manifest.csv"
    assert list((output_dir / "masks" / "benign").glob("*_mask.png"))


def test_empty_sample_list_round_trips_to_empty_list(tmp_path):
    manifest_path = save_manifest([], tmp_path / "processed")

    assert load_manifest(manifest_path) == []
