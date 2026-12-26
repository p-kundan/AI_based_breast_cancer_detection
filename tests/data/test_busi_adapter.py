import numpy as np
from PIL import Image

from src.data.busi_adapter import load_busi_dataset, resize_image_and_mask


def _save_png(path, array):
    Image.fromarray(array).save(path)


def test_assigns_label_from_class_folder(tmp_path):
    benign_dir = tmp_path / "benign"
    benign_dir.mkdir()
    image = np.zeros((10, 10), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    _save_png(benign_dir / "benign (1).png", image)
    _save_png(benign_dir / "benign (1)_mask.png", mask)

    samples = load_busi_dataset(tmp_path, seed=42)

    assert len(samples) == 1
    assert samples[0].label == "benign"


def test_merges_multiple_mask_files_into_one_union_mask(tmp_path):
    malignant_dir = tmp_path / "malignant"
    malignant_dir.mkdir()
    image = np.zeros((10, 10), dtype=np.uint8)
    mask_a = np.zeros((10, 10), dtype=np.uint8)
    mask_a[0:3, 0:3] = 255
    mask_b = np.zeros((10, 10), dtype=np.uint8)
    mask_b[7:10, 7:10] = 255
    _save_png(malignant_dir / "malignant (1).png", image)
    _save_png(malignant_dir / "malignant (1)_mask.png", mask_a)
    _save_png(malignant_dir / "malignant (1)_mask_1.png", mask_b)

    samples = load_busi_dataset(tmp_path, seed=42)

    assert len(samples) == 1
    merged = samples[0].mask
    assert merged[0, 0] != 0
    assert merged[9, 9] != 0
    assert merged[5, 5] == 0


def test_synthesizes_all_zero_mask_for_normal_class_with_no_mask_file(tmp_path):
    normal_dir = tmp_path / "normal"
    normal_dir.mkdir()
    image = np.zeros((10, 10), dtype=np.uint8)
    _save_png(normal_dir / "normal (1).png", image)

    samples = load_busi_dataset(tmp_path, seed=42)

    assert len(samples) == 1
    assert samples[0].mask.shape == image.shape
    assert np.all(samples[0].mask == 0)


def _random_image(index, size=(10, 10)):
    rng = np.random.RandomState(index)
    return rng.randint(0, 256, size=size, dtype=np.uint8)


def test_duplicate_pair_lands_in_same_split_and_split_is_not_degenerate(tmp_path):
    benign_dir = tmp_path / "benign"
    benign_dir.mkdir()
    mask = np.zeros((10, 10), dtype=np.uint8)

    for i in range(1, 13):
        _save_png(benign_dir / f"benign ({i}).png", _random_image(i))
        _save_png(benign_dir / f"benign ({i})_mask.png", mask)

    duplicate_image = _random_image(100)
    _save_png(benign_dir / "benign (13).png", duplicate_image)
    _save_png(benign_dir / "benign (13)_mask.png", mask)
    _save_png(benign_dir / "benign (14).png", duplicate_image)
    _save_png(benign_dir / "benign (14)_mask.png", mask)

    samples = load_busi_dataset(tmp_path, seed=42)
    by_name = {s.image_path.name: s for s in samples}

    assert by_name["benign (13).png"].split == by_name["benign (14).png"].split

    splits_seen = {s.split for s in samples}
    assert len(splits_seen) > 1


def test_stratifies_split_independently_per_class(tmp_path):
    for label in ("benign", "malignant"):
        class_dir = tmp_path / label
        class_dir.mkdir()
        mask = np.zeros((10, 10), dtype=np.uint8)
        offset = 0 if label == "benign" else 1000

        for i in range(1, 13):
            _save_png(class_dir / f"{label} ({i}).png", _random_image(offset + i))
            _save_png(class_dir / f"{label} ({i})_mask.png", mask)

        duplicate_image = _random_image(offset + 100)
        _save_png(class_dir / f"{label} (13).png", duplicate_image)
        _save_png(class_dir / f"{label} (13)_mask.png", mask)
        _save_png(class_dir / f"{label} (14).png", duplicate_image)
        _save_png(class_dir / f"{label} (14)_mask.png", mask)

    samples = load_busi_dataset(tmp_path, seed=42)

    for label in ("benign", "malignant"):
        splits_for_label = {s.split for s in samples if s.label == label}
        assert splits_for_label == {"train", "val", "test"}


def test_same_seed_reproduces_the_same_split_assignment(tmp_path):
    benign_dir = tmp_path / "benign"
    benign_dir.mkdir()
    mask = np.zeros((10, 10), dtype=np.uint8)
    for i in range(1, 15):
        _save_png(benign_dir / f"benign ({i}).png", _random_image(i))
        _save_png(benign_dir / f"benign ({i})_mask.png", mask)

    first_run = load_busi_dataset(tmp_path, seed=42)
    second_run = load_busi_dataset(tmp_path, seed=42)

    first_splits = {s.image_path.name: s.split for s in first_run}
    second_splits = {s.image_path.name: s.split for s in second_run}
    assert first_splits == second_splits


def test_resizes_image_bilinear_and_mask_nearest_neighbor():
    image = np.zeros((4, 4), dtype=np.uint8)
    image[:, 2:] = 255
    mask = image.copy()

    resized_image, resized_mask = resize_image_and_mask(image, mask, size=(8, 8))

    assert resized_image.shape == (8, 8)
    assert resized_mask.shape == (8, 8)
    assert set(np.unique(resized_mask).tolist()).issubset({0, 255})
    assert not set(np.unique(resized_image).tolist()).issubset({0, 255})
