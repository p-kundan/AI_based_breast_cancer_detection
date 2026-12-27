import torch

from src.models.unet import build_unet_segmentation_model
from src.segmentation.losses import dice_loss

BATCH_SIZE = 2
IMAGE_SIZE = 32


def _tiny_batch():
    images = torch.rand(BATCH_SIZE, 1, IMAGE_SIZE, IMAGE_SIZE)
    masks = (torch.rand(BATCH_SIZE, 1, IMAGE_SIZE, IMAGE_SIZE) > 0.5).float()
    return images, masks


def test_unet_outputs_one_logit_map_per_image_matching_input_spatial_size():
    model = build_unet_segmentation_model()
    images, _ = _tiny_batch()

    logits = model(images)

    assert logits.shape == (BATCH_SIZE, 1, IMAGE_SIZE, IMAGE_SIZE)


def test_same_seed_reproduces_identical_initial_weights():
    model_a = build_unet_segmentation_model(seed=42)
    model_b = build_unet_segmentation_model(seed=42)

    first_param_a = next(model_a.parameters())
    first_param_b = next(model_b.parameters())
    assert torch.equal(first_param_a, first_param_b)


def test_different_seeds_produce_different_initial_weights():
    model_a = build_unet_segmentation_model(seed=1)
    model_b = build_unet_segmentation_model(seed=2)

    first_param_a = next(model_a.parameters())
    first_param_b = next(model_b.parameters())
    assert not torch.equal(first_param_a, first_param_b)


def test_one_training_step_with_dice_loss_runs_without_error():
    model = build_unet_segmentation_model(seed=42)
    images, masks = _tiny_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    optimizer.zero_grad()
    logits = model(images)
    loss = dice_loss(logits, masks)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
