"""
[Input: image (H, W) float/uint8 array; mask (H, W) uint8 array, lesion ROI,
        nonzero = foreground, aligned with image]
        │
        ▼
[wrap as single-slice (1, H, W) SimpleITK images] ──► [PyRadiomics
 RadiomicsFeatureExtractor.execute, restricted via a dedicated params file
 to shape2D/firstorder/glcm (config/busi_radiomics_params.yaml)]
        │
        ▼
[drop diagnostics_* keys, cast every value to float]
        │
        ▼
[Output: dict[str, float], one entry per enabled PyRadiomics feature]
"""

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor


class RadiomicsExtractor:
    """Wraps PyRadiomics' `RadiomicsFeatureExtractor` for Phase 1's 2D BUSI
    lesion ROIs.

    Restricted to shape, first-order, and GLCM feature classes (chosen for
    robustness to ultrasound speckle noise, per the Phase 1 spec) via
    `params_file`, never hardcoded here, so the restricted set can be
    widened later by editing that file alone.

    Attributes:
        params_file (str | pathlib.Path): The PyRadiomics parameters file
            this instance was built from.
    """

    def __init__(self, params_file):
        """
        Args:
            params_file (str | pathlib.Path): Path to a PyRadiomics
                parameters YAML file (e.g. `config/busi_radiomics_params.
                yaml`) defining the enabled feature classes and
                extraction settings. Required, not defaulted here, so the
                path always flows in from the caller (script, notebook,
                or test) rather than being baked into this module — this
                mirrors every other `src/` module's config handling (e.g.
                `src.training.trainer.Trainer`'s `checkpoint_dir`), none
                of which default to a repo-relative path from inside
                `src/`, where it would silently depend on the running
                process's current working directory.

        Raises:
            FileNotFoundError: If `params_file` does not exist (propagated
                from PyRadiomics' own parameters-file loader).
        """
        self.params_file = params_file
        self._extractor = featureextractor.RadiomicsFeatureExtractor(str(params_file))

    def extract(self, image, mask):
        """Extract radiomics features from one image/mask pair.

        Args:
            image (np.ndarray): Shape (H, W), the lesion ROI's source
                image (grayscale ultrasound).
            mask (np.ndarray): Shape (H, W), aligned with `image`;
                nonzero pixels (any value, e.g. the 0/255 a merged BUSI
                mask carries) mark the lesion foreground. Binarized to
                {0, 1} before extraction to match `self.params_file`'s
                `label: 1` setting, regardless of the source mask's raw
                foreground pixel value.

        Returns:
            dict[str, float]: One entry per feature enabled by
            `self.params_file` (e.g. `original_shape2D_Elongation`,
            `original_firstorder_Mean`, `original_glcm_Contrast`),
            with PyRadiomics' `diagnostics_*` metadata keys stripped and
            every value cast to a plain `float`.

        Raises:
            ValueError: If `mask` has no foreground (nonzero) pixels —
                radiomics features have no lesion ROI to describe.
            RuntimeError: If `image` and `mask` have mismatched (H, W)
                shapes (propagated from SimpleITK).
        """
        if not np.any(mask):
            raise ValueError(
                "mask has no foreground pixels; cannot extract radiomics "
                "features from an empty lesion ROI"
            )

        binary_mask = (np.asarray(mask) > 0).astype(np.uint8)
        sitk_image = sitk.GetImageFromArray(
            np.asarray(image, dtype=np.float64)[np.newaxis, :, :]
        )
        sitk_mask = sitk.GetImageFromArray(binary_mask[np.newaxis, :, :])
        raw_features = self._extractor.execute(sitk_image, sitk_mask)
        return {
            name: float(np.real(value))
            for name, value in raw_features.items()
            if not name.startswith("diagnostics_")
        }
