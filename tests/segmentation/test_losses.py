import torch

from src.segmentation.losses import dice_loss


def test_perfect_prediction_yields_near_zero_loss():
    target = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    logits = (target * 2 - 1) * 10  # large positive where target=1, large negative where target=0

    loss = dice_loss(logits, target)

    assert loss.item() < 1e-3


def test_fully_inverted_prediction_yields_near_maximal_loss():
    target = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    logits = (target * -2 + 1) * 10  # inverted: large positive where target=0

    loss = dice_loss(logits, target)

    assert loss.item() > 0.9


def test_loss_is_differentiable_with_respect_to_logits():
    target = torch.zeros((1, 1, 4, 4))
    target[:, :, 1:3, 1:3] = 1.0
    logits = torch.randn((1, 1, 4, 4), requires_grad=True)

    loss = dice_loss(logits, target)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
