import numpy as np
import pytest

from src.radiomics_engine.extractor import RadiomicsExtractor

PARAMS_FILE = "config/busi_radiomics_params.yaml"


def _tiny_image_and_mask():
    image = np.zeros((20, 20), dtype=np.float64)
    image[5:15, 5:15] = 100.0
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[7:13, 7:13] = 1
    return image, mask


def test_extracts_only_shape_firstorder_and_glcm_features():
    extractor = RadiomicsExtractor(params_file=PARAMS_FILE)
    image, mask = _tiny_image_and_mask()

    features = extractor.extract(image, mask)

    assert len(features) > 0
    prefixes = {name.split("_")[1] for name in features}
    assert prefixes == {"shape2D", "firstorder", "glcm"}


def test_feature_values_are_plain_floats_with_no_diagnostics_keys():
    extractor = RadiomicsExtractor(params_file=PARAMS_FILE)
    image, mask = _tiny_image_and_mask()

    features = extractor.extract(image, mask)

    assert all(isinstance(value, float) for value in features.values())
    assert not any(name.startswith("diagnostics_") for name in features)


def test_accepts_a_255_valued_mask_like_a_merged_busi_mask():
    extractor = RadiomicsExtractor(params_file=PARAMS_FILE)
    image, _ = _tiny_image_and_mask()
    mask_255 = np.zeros((20, 20), dtype=np.uint8)
    mask_255[7:13, 7:13] = 255  # src.data.busi_adapter._merge_masks uses raw 0/255 PNG values

    features = extractor.extract(image, mask_255)

    assert len(features) > 0


def test_raises_on_empty_mask():
    extractor = RadiomicsExtractor(params_file=PARAMS_FILE)
    image, _ = _tiny_image_and_mask()
    empty_mask = np.zeros((20, 20), dtype=np.uint8)

    with pytest.raises(ValueError):
        extractor.extract(image, empty_mask)


def test_raises_on_mismatched_image_and_mask_shapes():
    extractor = RadiomicsExtractor(params_file=PARAMS_FILE)
    image, _ = _tiny_image_and_mask()
    mismatched_mask = np.zeros((10, 10), dtype=np.uint8)
    mismatched_mask[2:5, 2:5] = 1

    with pytest.raises(RuntimeError):
        extractor.extract(image, mismatched_mask)
