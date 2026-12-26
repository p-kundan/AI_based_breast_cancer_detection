"""Resolves the raw BUSI directory the Dataset Adapter should read.

Flow:
[Input: kaggle_input_dir (path), dataset_id (str)]
        │
        ▼
  kaggle_input_dir.exists()?
   ├─ yes ──► [Output: kaggle_input_dir (pathlib.Path)]
   └─ no  ──► downloader(dataset_id) ──► [Output: downloaded dir (pathlib.Path)]
"""

from pathlib import Path

BUSI_DATASET_ID = "aryashah2k/breast-ultrasound-images-dataset"


def _kagglehub_download(dataset_id):
    """Default fallback downloader, backed by the kagglehub package.

    Args:
        dataset_id (str): kagglehub dataset identifier, e.g.
            "owner/dataset-name".

    Returns:
        str: Local filesystem path kagglehub downloaded the dataset to.

    Raises:
        ImportError: If the kagglehub package is not installed. Import is
            deferred to this function so callers that inject their own
            downloader (e.g. in tests) never need kagglehub installed.
    """
    import kagglehub

    return kagglehub.dataset_download(dataset_id)


def resolve_raw_data_dir(kaggle_input_dir, dataset_id=BUSI_DATASET_ID, downloader=None):
    """Resolve the raw BUSI directory: the native Kaggle path if present,
    else a kagglehub (or injected) download.

    Args:
        kaggle_input_dir (str | pathlib.Path): Natively attached Kaggle
            input path to check first.
        dataset_id (str): kagglehub dataset id passed to the fallback
            downloader.
        downloader (Callable[[str], str] | None): Injectable fallback,
            called as downloader(dataset_id); defaults to
            _kagglehub_download.

    Returns:
        pathlib.Path: kaggle_input_dir if it exists, else
        Path(downloader(dataset_id)).

    Raises:
        Whatever downloader raises when kaggle_input_dir does not exist —
        e.g. ImportError from the default downloader if kagglehub is not
        installed and no fallback was injected.
    """
    kaggle_input_dir = Path(kaggle_input_dir)
    if kaggle_input_dir.exists():
        return kaggle_input_dir

    downloader = downloader or _kagglehub_download
    return Path(downloader(dataset_id))
