"""
[Input: samples (list of objects with .image_path/.mask/.label/.split, from
        any Dataset Adapter), split (str), lesion_classes (tuple[str]),
        image_size]
        │
        ▼
[filter to split + benign/malignant only (Ticket 03: `normal` carries only a
 synthesized all-zero mask and must never enter segmentation training)]
        │
        ▼
[PIL grayscale load] ──► [resize_image_and_mask: bilinear image / nearest mask]
        │
        ▼
[Output: (image: torch.FloatTensor (1, H, W) in [0, 1],
          mask: torch.FloatTensor (1, H, W) in {0, 1})]
"""

import numpy as np
import torch
from PIL import Image

from src.data.busi_adapter import resize_image_and_mask

LESION_CLASSES = ("benign", "malignant")


class AdapterSegmentationDataset(torch.utils.data.Dataset):
    """Adapts any Dataset Adapter's samples into (image, mask) tensors for
    U-Net segmentation training.

    Dataset-agnostic: works with any samples whose entries expose
    `.image_path`, `.mask`, `.label`, and `.split` (e.g. a BusiSample from
    `src.data.busi_adapter`, or a future CBIS-DDSM adapter's output), so
    segmentation model/training code never needs to change per dataset.

    Restricted to `lesion_classes` (benign/malignant by default) per the
    Phase 1 spec: `normal`-class images carry only a synthesized all-zero
    mask for tensor-shape consistency elsewhere in the pipeline, and must
    be excluded from segmentation training entirely rather than merely
    masked out of the loss.

    Attributes:
        samples (list): The subset of the input samples matching `split`
            and `lesion_classes`.
        image_size (tuple[int, int]): Target (width, height) in pixels.
    """

    def __init__(self, samples, split, lesion_classes=LESION_CLASSES, image_size=(224, 224)):
        """
        Args:
            samples (list): Dataset Adapter samples, each with
                `.image_path` (path-like), `.mask` ((H, W) uint8
                np.ndarray), `.label` (str), `.split` (str).
            split (str): Only samples whose `.split == split` are kept.
            lesion_classes (tuple[str]): Only samples whose `.label` is in
                this collection are kept; `normal` is excluded by default.
            image_size (tuple[int, int]): Target (width, height) in
                pixels for the resized image and mask.
        """
        self.samples = [
            sample
            for sample in samples
            if sample.split == split and sample.label in lesion_classes
        ]
        self.image_size = image_size

    def __len__(self):
        """
        Returns:
            int: Number of samples in this split/lesion-class subset.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """
        Args:
            index (int): Position within this split's samples.

        Returns:
            tuple[torch.FloatTensor, torch.FloatTensor]: (image, mask).
            image has shape (1, H, W) = (1, image_size[1], image_size[0]),
            values in [0, 1]; mask has the same shape, values in {0, 1}.
            Image and mask are resized with identical geometric transforms
            (bilinear for the image, nearest-neighbor for the mask).

        Raises:
            FileNotFoundError: If the sample's image_path does not exist.
        """
        sample = self.samples[index]
        image = np.array(Image.open(sample.image_path).convert("L"))
        resized_image, resized_mask = resize_image_and_mask(
            image, sample.mask, self.image_size
        )
        image_tensor = torch.from_numpy(resized_image.astype(np.float32) / 255.0).unsqueeze(0)
        mask_tensor = torch.from_numpy((resized_mask > 0).astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor
