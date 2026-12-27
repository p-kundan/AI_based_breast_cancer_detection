"""
[Input: (N, 3, H, W) image tensor, model, target_layer (final conv block)]
        │
        ▼
[forward pass ──► hook captures activations (N, C, Hf, Wf)]
[backward pass on chosen class logit ──► hook captures gradients (N, C, Hf, Wf)]
        │
        ▼
[channel-weighted sum ──► ReLU ──► bilinear upsample to (H, W) ──► per-sample [0, 1] normalize]
        │
        ▼
[Output: (N, H, W) float numpy array, one Grad-CAM heatmap per image]
"""

import torch
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM glue for inspecting a classifier's final conv block.

    Attributes:
        model (torch.nn.Module): The classifier to explain.
        target_layer (torch.nn.Module): The layer whose activations/
            gradients are hooked (the final conv block, e.g. ResNet18's
            `layer4`).
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model (torch.nn.Module): The classifier to explain.
            target_layer (torch.nn.Module): Layer to hook, typically the
                model's final convolutional block.
        """
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, module_input, output):
        """Forward-hook callback: cache `target_layer`'s output activations.

        Args:
            module (torch.nn.Module): `target_layer` itself (hook signature).
            module_input (tuple): `target_layer`'s input tensors (unused).
            output (torch.Tensor): Shape (N, C, Hf, Wf), `target_layer`'s output.

        Returns:
            None. Sets `self._activations`.
        """
        self._activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        """Backward-hook callback: cache the gradient flowing into `target_layer`.

        Args:
            module (torch.nn.Module): `target_layer` itself (hook signature).
            grad_input (tuple): Gradient w.r.t. `target_layer`'s inputs (unused).
            grad_output (tuple[torch.Tensor]): grad_output[0] has shape
                (N, C, Hf, Wf), the gradient w.r.t. `target_layer`'s output.

        Returns:
            None. Sets `self._gradients`.
        """
        self._gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        """Compute a Grad-CAM heatmap per image in the batch.

        Args:
            input_tensor (torch.Tensor): Shape (N, 3, H, W).
            class_idx (int | None): Class to explain. If None, each
                image uses its own predicted (argmax) class.

        Returns:
            np.ndarray: Shape (N, H, W), float, each image's heatmap
            independently normalized to [0, 1]. Always a CPU array, even
            when `input_tensor`/`self.model` are on a CUDA device.
        """
        self.model.zero_grad()
        logits = self.model(input_tensor)

        if class_idx is None:
            target_classes = logits.argmax(dim=1)
        else:
            target_classes = torch.full(
                (logits.shape[0],), class_idx, dtype=torch.long, device=logits.device
            )

        selected_logits = logits.gather(1, target_classes.view(-1, 1)).squeeze(1)
        selected_logits.sum().backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)

        flat_cam = cam.view(cam.shape[0], -1)
        cam_min = flat_cam.min(dim=1).values.view(-1, 1, 1)
        cam_max = flat_cam.max(dim=1).values.view(-1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach().cpu().numpy()
