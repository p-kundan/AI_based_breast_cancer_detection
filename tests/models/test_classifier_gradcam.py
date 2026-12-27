import torch

from src.models.classifier import build_resnet18_classifier
from src.models.gradcam import GradCAM

BATCH_SIZE = 2
IMAGE_SIZE = 224
NUM_CLASSES = 3


def _tiny_batch():
    images = torch.rand(BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE)
    labels = torch.tensor([0, 1])
    return images, labels


def test_classifier_outputs_one_logit_vector_per_class_per_image():
    model = build_resnet18_classifier(num_classes=NUM_CLASSES, pretrained=False)
    images, _ = _tiny_batch()

    logits = model(images)

    assert logits.shape == (BATCH_SIZE, NUM_CLASSES)


def test_gradcam_outputs_one_heatmap_per_image_matching_input_spatial_size():
    model = build_resnet18_classifier(num_classes=NUM_CLASSES, pretrained=False)
    images, _ = _tiny_batch()
    gradcam = GradCAM(model, target_layer=model.layer4)

    heatmaps = gradcam.generate(images)

    assert heatmaps.shape == (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE)
    assert heatmaps.min() >= 0.0
    assert heatmaps.max() <= 1.0


def test_one_training_step_runs_without_error():
    model = build_resnet18_classifier(num_classes=NUM_CLASSES, pretrained=False)
    images, labels = _tiny_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
