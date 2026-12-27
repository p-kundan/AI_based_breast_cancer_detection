"""
[Input: (N, 1, H, W) float tensor, grayscale ultrasound]
        │
        ▼
[MONAI UNet (2D, trained from scratch, no ImageNet weights apply to a
 single-channel lesion-segmentation task)]
        │
        ▼
[Output: (N, 1, H, W) pre-sigmoid logits]
"""

import torch
from monai.networks.nets import UNet


def build_unet_segmentation_model(
    in_channels=1,
    out_channels=1,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    seed=None,
):
    """Build a 2D MONAI U-Net for binary lesion segmentation.

    Trained only on benign/malignant images with real (merged) lesion
    masks (see `src.data.segmentation_dataset.AdapterSegmentationDataset`,
    which excludes `normal` before any batch reaches this model).

    Args:
        in_channels (int): Input channel count; 1 for grayscale ultrasound
            (no 3-channel replication, unlike the ImageNet-pretrained
            classifier in `src.models.classifier`, since this U-Net has no
            pretrained stem to match).
        out_channels (int): Output channel count; 1 for a single binary
            lesion mask.
        channels (Sequence[int]): Feature-map depth at each U-Net
            resolution level.
        strides (Sequence[int]): Downsampling stride between consecutive
            `channels` levels; length must be `len(channels) - 1`.
        num_res_units (int): Number of residual units per U-Net block.
        seed (int | None): If given, seeds `torch.manual_seed` immediately
            before construction, so the model's random initialization is
            reproducible. Does not affect any later training randomness.

    Returns:
        torch.nn.Module: A MONAI `UNet` mapping (N, in_channels, H, W) to
        (N, out_channels, H, W) pre-sigmoid logits.
    """
    if seed is not None:
        torch.manual_seed(seed)
    return UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
    )
