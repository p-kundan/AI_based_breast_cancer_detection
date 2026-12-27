"""
[Input: model (trained Ticket 02 classifier), images (N, 3, H, W) float tensor,
        device, penultimate_layer (defaults to model.avgpool)]
        │
        ▼
[forward hook on penultimate_layer] ──► [model.eval() + torch.no_grad() forward pass
 — frozen: no gradient flows back into the CNN]
        │
        ▼
[flatten hooked activations, move to CPU]
        │
        ▼
[Output: (N, C) float tensor, C = penultimate_layer's output channel count
         (512 for ResNet18's avgpool)]
"""

import torch


def extract_penultimate_embeddings(model, images, device="cpu", penultimate_layer=None):
    """Extract frozen penultimate-layer embeddings from a trained classifier.

    Stage one of the fusion classifier's two-stage training (Ticket 05 /
    spec item 22): embeddings are computed once under `torch.no_grad()`
    with the model in eval mode, so no gradient ever flows back into the
    CNN and `model`'s parameters are left unmodified — the two stages stay
    decoupled and the CNN is never backpropagated through twice.

    Args:
        model (torch.nn.Module): Trained classifier (e.g.
            `src.models.classifier.build_resnet18_classifier`'s output,
            with weights loaded from a checkpoint).
        images (torch.Tensor): Shape (N, 3, H, W).
        device (str): torch device string to run the forward pass on.
        penultimate_layer (torch.nn.Module | None): Layer to hook for the
            embedding; defaults to `model.avgpool` (ResNet18's penultimate
            layer, output shape (N, 512, 1, 1)) when None.

    Returns:
        torch.Tensor: Shape (N, C), C = penultimate_layer's output channel
        count. Always a CPU tensor, detached from any autograd graph.

    Raises:
        RuntimeError: If `images`' channel count mismatches what `model`
            expects (propagated from the forward pass).
    """
    layer = penultimate_layer if penultimate_layer is not None else model.avgpool
    activations = {}

    def _save_activations(module, module_input, output):
        activations["value"] = output.detach()

    handle = layer.register_forward_hook(_save_activations)
    try:
        model.to(device)
        model.eval()
        with torch.no_grad():
            model(images.to(device))
    finally:
        handle.remove()

    return activations["value"].flatten(start_dim=1).cpu()
