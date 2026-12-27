"""
[Input: (N, 3, H, W) float tensor, grayscale replicated to 3 channels]
        │
        ▼
[torchvision resnet18 (ImageNet-pretrained, fc replaced)]
        │
        ▼
[Output: (N, num_classes) logits]
"""

import torch
import torch.nn as nn
import torchvision.models as models


def build_resnet18_classifier(num_classes=3, pretrained=True, seed=None):
    """Build an ImageNet-pretrained ResNet18 for N-class classification.

    No architecture surgery is needed on the input side: a grayscale
    ultrasound image is replicated to 3 channels (see
    `src.data.classification_dataset`) before reaching this model, so the
    stock ResNet18 stem is used unmodified. Only the final fully-connected
    layer is replaced to match `num_classes`.

    Args:
        num_classes (int): Size of the classifier's output layer (3 for
            Phase 1's benign/malignant/normal task).
        pretrained (bool): If True, load ImageNet-pretrained weights for
            every layer except the replaced final fc layer.
        seed (int | None): If given, seeds `torch.manual_seed` immediately
            before construction, so the replaced fc layer's random
            initialization (and, with `pretrained=False`, the whole
            model's) is reproducible. Does not affect any later training
            randomness, which `src.training.trainer.Trainer`'s own seed
            governs.

    Returns:
        torch.nn.Module: A ResNet18 with `.fc` replaced by
        `nn.Linear(in_features, num_classes)`.
    """
    if seed is not None:
        torch.manual_seed(seed)
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
