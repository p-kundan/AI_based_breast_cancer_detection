from pathlib import Path

from src.data.busi_paths import resolve_raw_data_dir


def test_uses_kaggle_native_path_without_downloading_when_it_exists(tmp_path):
    kaggle_input_dir = tmp_path / "kaggle_input"
    kaggle_input_dir.mkdir()

    def downloader_that_must_not_be_called(dataset_id):
        raise AssertionError("downloader should not be called when the Kaggle path exists")

    resolved = resolve_raw_data_dir(
        kaggle_input_dir=kaggle_input_dir, downloader=downloader_that_must_not_be_called
    )

    assert resolved == Path(kaggle_input_dir)


def test_falls_back_to_downloader_when_kaggle_native_path_is_absent(tmp_path):
    kaggle_input_dir = tmp_path / "kaggle_input"  # deliberately never created
    downloaded_dir = tmp_path / "downloaded"
    downloaded_dir.mkdir()
    seen_dataset_ids = []

    def fake_downloader(dataset_id):
        seen_dataset_ids.append(dataset_id)
        return str(downloaded_dir)

    resolved = resolve_raw_data_dir(kaggle_input_dir=kaggle_input_dir, downloader=fake_downloader)

    assert resolved == downloaded_dir
    assert seen_dataset_ids == ["aryashah2k/breast-ultrasound-images-dataset"]
