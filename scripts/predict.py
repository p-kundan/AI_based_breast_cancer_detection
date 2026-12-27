"""
[Input: config/busi_config.yaml, --image path/to/image.png, --checkpoint]
        │
        ▼
[PIL grayscale load + resize (bilinear) + replicate to 3 channels]
        │
        ▼
[ResNet18 (Ticket 02 checkpoint) ──► softmax ──► argmax]
        │
        ├─ --gradcam ──► GradCAM over model's gradcam_target_layer ──►
        │                output_dir/<stem>_gradcam.png
        │
        ▼
[Output: {"predicted_label": str, "probabilities": dict[str, float],
          "gradcam_path": str | None}]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.classifier import build_resnet18_classifier
from src.models.gradcam import GradCAM
from src.utils.checkpoints import load_checkpoint_for_eval
from src.utils.config import load_yaml_config

DEFAULT_OUTPUT_DIR = Path("outputs/predictions")


def _load_image_tensor(image_path, image_size):
    """Load a single image the same way
    `src.data.classification_dataset.AdapterClassificationDataset` does.

    Args:
        image_path (str | pathlib.Path): Path to an image file.
        image_size (tuple[int, int]): Target (width, height) in pixels.

    Returns:
        torch.Tensor: Shape (3, H, W), values in [0, 1], grayscale content
        replicated across all 3 channels.

    Raises:
        FileNotFoundError: If image_path does not exist.
    """
    image = Image.open(image_path).convert("L").resize(image_size, Image.BILINEAR)
    array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1)


def run_prediction(
    config, image_path, checkpoint=None, device="cpu", gradcam=False,
    output_dir=DEFAULT_OUTPUT_DIR,
):
    """Run the Ticket 02 classifier on one new image.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`model`/
            `training`.
        image_path (str | pathlib.Path): Path to the image to classify.
        checkpoint (str | pathlib.Path | None): Path to a classifier
            `best.pt`; defaults to `training.checkpoint_dir/best.pt` from
            `config` when None, so the checkpoint location is never
            hardcoded independently of the config that trained it.
        device (str): torch device string.
        gradcam (bool): If True, also save a Grad-CAM overlay to
            `output_dir`.
        output_dir (str | pathlib.Path): Directory the Grad-CAM overlay
            (if requested) is written to.

    Returns:
        dict: {"predicted_label": str, "probabilities": dict[str, float],
        "gradcam_path": str | None}.

    Raises:
        FileNotFoundError: If image_path or checkpoint does not exist.
    """
    classes = config["model"]["classes"]
    image_size = tuple(config["data"]["image_size"])
    checkpoint = checkpoint or Path(config["training"]["checkpoint_dir"]) / "best.pt"
    image_tensor = _load_image_tensor(image_path, image_size).unsqueeze(0)

    model = build_resnet18_classifier(num_classes=len(classes), pretrained=False)
    load_checkpoint_for_eval(model, checkpoint, device=device)

    gradcam_path = None
    if gradcam:
        target_layer = getattr(model, config["model"]["gradcam_target_layer"])
        cam = GradCAM(model, target_layer=target_layer)
        heatmap = cam.generate(image_tensor.to(device))[0]
        with torch.no_grad():
            logits = model(image_tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        gradcam_path = output_dir / f"{Path(image_path).stem}_gradcam.png"

        plt.figure(figsize=(4, 4))
        plt.imshow(image_tensor[0, 0], cmap="gray")
        plt.imshow(heatmap, cmap="jet", alpha=0.4)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(gradcam_path, bbox_inches="tight", dpi=150)
        plt.close()
    else:
        with torch.no_grad():
            logits = model(image_tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]

    predicted_index = int(probs.argmax().item())
    return {
        "predicted_label": classes[predicted_index],
        "probabilities": dict(zip(classes, probs.tolist())),
        "gradcam_path": str(gradcam_path) if gradcam_path else None,
    }


def main():
    """CLI entry point: parse args, load the BUSI config, and predict.

    Returns:
        None. Prints the prediction result as JSON.
    """
    parser = argparse.ArgumentParser(description="Predict a label for one BUSI image.")
    parser.add_argument("--config", default="config/busi_config.yaml")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--checkpoint", default=None,
        help="Defaults to training.checkpoint_dir/best.pt from --config.",
    )
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    result = run_prediction(
        config, args.image, checkpoint=args.checkpoint, device=args.device,
        gradcam=args.gradcam,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
