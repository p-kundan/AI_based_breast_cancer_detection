import torch

from src.fusion_classifier.embeddings import extract_penultimate_embeddings
from src.models.classifier import build_resnet18_classifier

BATCH_SIZE = 3
IMAGE_SIZE = 32
EMBEDDING_DIM = 512  # ResNet18 avgpool output channels


def _tiny_batch():
    return torch.rand(BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE)


def test_embeddings_have_shape_batch_by_embedding_dim():
    model = build_resnet18_classifier(num_classes=2, pretrained=False)

    embeddings = extract_penultimate_embeddings(model, _tiny_batch())

    assert embeddings.shape == (BATCH_SIZE, EMBEDDING_DIM)


def test_embeddings_carry_no_gradient():
    model = build_resnet18_classifier(num_classes=2, pretrained=False)

    embeddings = extract_penultimate_embeddings(model, _tiny_batch())

    assert embeddings.requires_grad is False
    assert embeddings.grad_fn is None


def test_extraction_leaves_model_parameters_unchanged():
    model = build_resnet18_classifier(num_classes=2, pretrained=False)
    params_before = [param.clone() for param in model.parameters()]

    extract_penultimate_embeddings(model, _tiny_batch())

    for before, after in zip(params_before, model.parameters()):
        assert torch.equal(before, after)


def test_same_input_produces_identical_embeddings():
    model = build_resnet18_classifier(num_classes=2, pretrained=False)
    images = _tiny_batch()

    first = extract_penultimate_embeddings(model, images)
    second = extract_penultimate_embeddings(model, images)

    assert torch.equal(first, second)
