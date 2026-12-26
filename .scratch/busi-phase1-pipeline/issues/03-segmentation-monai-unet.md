# 03: Segmentation — MONAI U-Net on lesion images

**What to build:** In the Phase 1 notebook, a MONAI U-Net trained to segment lesions, using the Dataset Adapter's merged masks (Ticket 01), restricted to benign and malignant images only. `normal`-class images are excluded from the segmentation loss entirely — their synthesized all-zero mask exists only to keep dataloader tensor shapes uniform, and must not be treated as a meaningful training target. Image and mask receive identical geometric transforms (bilinear interpolation for the image, nearest-neighbor for the mask).

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] U-Net (via MONAI) trains only on benign/malignant images with real (merged) lesion masks
- [ ] `normal`-class images are excluded from the segmentation loss computation, even though they carry a synthesized all-zero mask for tensor-shape consistency elsewhere in the pipeline
- [ ] Image/mask pairs receive identical geometric transforms during augmentation: bilinear for the image, nearest-neighbor for the mask
- [ ] Image size is 224×224, consistent with the shared global config
- [ ] A fixed seed governs model initialization and training
- [ ] A shape/interface smoke test feeds tiny synthetic tensors through the U-Net glue code and asserts correct output shapes and that one forward/training step runs without error, without re-testing MONAI's U-Net internals
