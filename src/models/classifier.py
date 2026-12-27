"""
[Input: (N, 3, H, W) float tensor, grayscale replicated to 3 channels]
        │
        ▼
[torchvision resnet18 (ImageNet-pretrained, fc replaced)]
        │
        ▼
[Output: (N, num_classes) logits]
"""

import torch.nn as nn
import torchvision.models as models


def build_resnet18_classifier(num_classes=3, pretrained=True):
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

    Returns:
        torch.nn.Module: A ResNet18 with `.fc` replaced by
        `nn.Linear(in_features, num_classes)`.
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
