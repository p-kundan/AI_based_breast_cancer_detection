import torch

from src.models.fusion_head import build_fusion_head

BATCH_SIZE = 4
INPUT_DIM = 10
NUM_CLASSES = 2


def _tiny_batch():
    features = torch.rand(BATCH_SIZE, INPUT_DIM)
    labels = torch.tensor([0, 1, 0, 1])
    return features, labels


def test_fusion_head_outputs_one_logit_vector_per_class_per_sample():
    model = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES)
    features, _ = _tiny_batch()

    logits = model(features)

    assert logits.shape == (BATCH_SIZE, NUM_CLASSES)


def test_same_seed_reproduces_identical_initialization():
    model_a = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES, seed=42)
    model_b = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES, seed=42)

    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(param_a, param_b)


def test_different_seeds_produce_different_initialization():
    model_a = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES, seed=1)
    model_b = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES, seed=2)

    first_params_a = next(model_a.parameters())
    first_params_b = next(model_b.parameters())
    assert not torch.equal(first_params_a, first_params_b)


def test_one_training_step_runs_without_error():
    model = build_fusion_head(input_dim=INPUT_DIM, num_classes=NUM_CLASSES)
    features, labels = _tiny_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    optimizer.zero_grad()
    logits = model(features)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
