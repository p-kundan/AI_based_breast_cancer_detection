from pathlib import Path

BUSI_DATASET_ID = "aryashah2k/breast-ultrasound-images-dataset"


def _kagglehub_download(dataset_id):
    import kagglehub

    return kagglehub.dataset_download(dataset_id)


def resolve_raw_data_dir(kaggle_input_dir, dataset_id=BUSI_DATASET_ID, downloader=None):
    kaggle_input_dir = Path(kaggle_input_dir)
    if kaggle_input_dir.exists():
        return kaggle_input_dir

    downloader = downloader or _kagglehub_download
    return Path(downloader(dataset_id))
