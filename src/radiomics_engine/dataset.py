"""
[Input: extractor (RadiomicsExtractor-like, exposing .extract(image, mask)),
        samples (list of objects with .image_path/.mask/.label/.split, from
        any Dataset Adapter), lesion_classes (tuple[str])]
        │
        ▼
[filter to benign/malignant only (Ticket 04: `normal` has no lesion ROI and
 is skipped entirely, never given a surrogate ROI)]
        │
        ▼
[PIL grayscale load] ──► [extractor.extract(image, sample.mask)]
        │
        ▼
[Output: list[tuple[sample, dict[str, float]]], one entry per kept sample]
"""

import numpy as np
from PIL import Image

LESION_CLASSES = ("benign", "malignant")


def extract_lesion_features(extractor, samples, lesion_classes=LESION_CLASSES):
    """Run radiomics extraction over a Dataset Adapter's lesion samples.

    Dataset-agnostic: works with any samples whose entries expose
    `.image_path`, `.mask`, `.label` (e.g. a BusiSample from
    `src.data.busi_adapter`, or a future CBIS-DDSM adapter's output), so
    this function never needs to change per dataset.

    Restricted to `lesion_classes` (benign/malignant by default) per
    ADR-0002: `normal`-class images have no lesion to extract features
    from, and are skipped entirely here rather than given a whole-image
    surrogate ROI.

    Args:
        extractor: Any object exposing `.extract(image, mask) ->
            dict[str, float]` (e.g. `src.radiomics_engine.extractor.
            RadiomicsExtractor`).
        samples (list): Dataset Adapter samples, each with `.image_path`
            (path-like), `.mask` ((H, W) uint8 np.ndarray), `.label`
            (str).
        lesion_classes (tuple[str]): Only samples whose `.label` is in
            this collection are kept; `normal` is excluded by default.

    Returns:
        list[tuple[Any, dict[str, float]]]: One (sample, features) pair
        per kept sample, in `samples`' original order.

    Raises:
        FileNotFoundError: If a kept sample's image_path does not exist.
        ValueError: If a kept sample's mask has no foreground pixels
            (propagated from the extractor).
    """
    results = []
    for sample in samples:
        if sample.label not in lesion_classes:
            continue
        image = np.array(Image.open(sample.image_path).convert("L"))
        features = extractor.extract(image, sample.mask)
        results.append((sample, features))
    return results
