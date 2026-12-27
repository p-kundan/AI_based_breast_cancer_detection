"""
[Input: samples (list of objects with .image_path/.label/.split, from any
        Dataset Adapter), split (str), classes (list[str]), image_size]
        │
        ▼
[filter to split] ──► [PIL grayscale load + resize (bilinear)] ──► [replicate to 3 channels]
        │
        ▼
[Output: (torch.FloatTensor (3, H, W) in [0, 1], int label index)]
"""

import numpy as np
import torch
from PIL import Image


class AdapterClassificationDataset(torch.utils.data.Dataset):
    """Adapts any Dataset Adapter's samples into (image, label) tensors
    for classifier training.

    Dataset-agnostic: works with any samples whose entries expose
    `.image_path`, `.label`, and `.split` (e.g. a BusiSample from
    `src.data.busi_adapter`, or a future CBIS-DDSM adapter's output),
    so classifier/training code never needs to change per dataset.

    Attributes:
        samples (list): The subset of the input samples matching `split`.
        classes (list[str]): Class names fixing label-to-index order.
        image_size (tuple[int, int]): Target (width, height) in pixels.
    """

    def __init__(self, samples, split, classes, image_size=(224, 224)):
        """
        Args:
            samples (list): Dataset Adapter samples, each with
                `.image_path` (path-like), `.label` (str), `.split` (str).
            split (str): Only samples whose `.split == split` are kept.
            classes (list[str]): Class names fixing label-to-index order;
                every sample's `.label` must appear in this list.
            image_size (tuple[int, int]): Target (width, height) in
                pixels for the resized image.
        """
        self.samples = [sample for sample in samples if sample.split == split]
        self.classes = classes
        self.image_size = image_size

    def __len__(self):
        """
        Returns:
            int: Number of samples in this split.
        """
        return len(self.samples)

    def __getitem__(self, index):
        """
        Args:
            index (int): Position within this split's samples.

        Returns:
            tuple[torch.FloatTensor, int]: (image, label_index).
            image has shape (3, H, W) = (3, image_size[1], image_size[0]),
            values in [0, 1], grayscale content replicated across all 3
            channels. label_index is the sample's label's position in
            `self.classes`.

        Raises:
            FileNotFoundError: If the sample's image_path does not exist.
            ValueError: If the sample's label is not present in `self.classes`.
        """
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("L").resize(
            self.image_size, Image.BILINEAR
        )
        array = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)
        label_index = self.classes.index(sample.label)
        return image_tensor, label_index
