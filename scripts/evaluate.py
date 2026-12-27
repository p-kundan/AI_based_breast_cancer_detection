"""
[Input: config/busi_config.yaml, data/processed/busi/manifest.csv, --model, --checkpoint]
        │
        ▼
[load_manifest ──► filter to --split (default "test")]
        │
        ├─ classifier/fusion ──► forward pass (fusion: features standardized
        │                        with the scaler fit during training), no grad
        │                        ──► src.evaluation.metrics.classification_report
        │                        ──► confusion-matrix heatmap
        └─ segmentation      ──► dice_loss over the split ──► mean Dice ──►
                                 (image, ground truth, predicted) overlay grid
        │
        ▼
[Output: report_dir/<model>_eval_report.json (classifier/fusion) +
         report_dir/<model>_confusion_matrix.png, or
         report_dir/segmentation_overlays.png]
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
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import FEATURE_SCALER_FILENAME, MODELS
from src.data.busi_adapter import load_manifest
from src.data.classification_dataset import AdapterClassificationDataset
from src.data.segmentation_dataset import AdapterSegmentationDataset
from src.evaluation.metrics import classification_report
from src.fusion_classifier.dataset import build_fusion_features
from src.models.classifier import build_resnet18_classifier
from src.models.fusion_head import build_fusion_head
from src.models.unet import build_unet_segmentation_model
from src.radiomics_engine.extractor import RadiomicsExtractor
from src.segmentation.losses import dice_loss
from src.utils.checkpoints import load_checkpoint_for_eval
from src.utils.config import load_yaml_config
from src.utils.feature_scaling import apply_scaler, load_scaler

DEFAULT_REPORT_DIR = Path("outputs/reports")


def _classify_loader(model, loader, classes, device):
    """Run a classifier (or fusion head) over `loader`, no gradient.

    Args:
        model (torch.nn.Module): Model in eval mode on `device`.
        loader (torch.utils.data.DataLoader): Yields (inputs, label_index).
        classes (list[str]): Class names fixing label-index order.
        device (str): torch device string.

    Returns:
        tuple[list[str], list[str], np.ndarray]: (y_true, y_pred, y_probs),
        y_probs shape (N, len(classes)).
    """
    y_true, y_pred, batched_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            probs = torch.softmax(model(inputs.to(device)), dim=1)
            preds = probs.argmax(dim=1)
            y_true.extend(classes[label] for label in labels.tolist())
            y_pred.extend(classes[pred] for pred in preds.tolist())
            batched_probs.append(probs.cpu().numpy())
    y_probs = np.concatenate(batched_probs, axis=0)
    return y_true, y_pred, y_probs


def _plot_confusion_matrix(matrix, labels, title, output_path):
    """Save a labeled confusion-matrix heatmap.

    Args:
        matrix (np.ndarray): Shape (C, C), rows=true, columns=predicted.
        labels (list[str]): Length C class names, in `matrix`'s order.
        title (str): Plot title.
        output_path (str | pathlib.Path): PNG path to save to.

    Returns:
        None.
    """
    fig, ax = plt.subplots(figsize=(1.5 * len(labels) + 2, 1.5 * len(labels) + 2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _evaluate_classifier(config, samples, checkpoint, device, split, report_dir):
    """Evaluate the Ticket 02 classifier.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`model`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to `split` here).
        checkpoint (str | pathlib.Path): Path to a classifier `best.pt`.
        device (str): torch device string.
        split (str): Which split to evaluate (e.g. "test").
        report_dir (str | pathlib.Path): Directory the report JSON and
            confusion-matrix plot are written to.

    Returns:
        dict: `src.evaluation.metrics.classification_report`'s output.
    """
    classes = config["model"]["classes"]
    image_size = tuple(config["data"]["image_size"])
    dataset = AdapterClassificationDataset(samples, split, classes, image_size)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"])

    model = build_resnet18_classifier(num_classes=len(classes), pretrained=False)
    load_checkpoint_for_eval(model, checkpoint, device=device)

    y_true, y_pred, y_probs = _classify_loader(model, loader, classes, device)
    report = classification_report(y_true, y_pred, y_probs, classes)
    _save_classification_report("classifier", report, classes, report_dir)
    return report


def _evaluate_fusion(config, samples, checkpoint, device, split, report_dir):
    """Evaluate the Ticket 05 fusion head.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`model`/
            `training`/`radiomics`/`fusion`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to `split` and to `fusion.classes` here).
        checkpoint (str | pathlib.Path): Path to a fusion-head `best.pt`.
        device (str): torch device string.
        split (str): Which split to evaluate (e.g. "test").
        report_dir (str | pathlib.Path): Directory the report JSON and
            confusion-matrix plot are written to.

    Returns:
        dict: `src.evaluation.metrics.classification_report`'s output.

    Raises:
        FileNotFoundError: If no classifier checkpoint exists yet (the
            fusion head's frozen embeddings depend on it), or if
            `checkpoint`'s directory has no `feature_scaler.pt` (the
            fusion head must have been trained via `scripts.train`, which
            fits and persists it).
    """
    classes = tuple(config["fusion"]["classes"])
    image_size = tuple(config["data"]["image_size"])

    classifier_checkpoint = Path(config["training"]["checkpoint_dir"]) / "best.pt"
    classifier = build_resnet18_classifier(
        num_classes=len(config["model"]["classes"]), pretrained=False
    )
    load_checkpoint_for_eval(classifier, classifier_checkpoint, device=device)

    extractor = RadiomicsExtractor(params_file=config["radiomics"]["params_file"])
    split_samples = [sample for sample in samples if sample.split == split]
    X, y, _ = build_fusion_features(
        classifier, extractor, split_samples, classes=classes,
        image_size=image_size, device=device,
    )
    feature_mean, feature_std = load_scaler(
        Path(checkpoint).parent / FEATURE_SCALER_FILENAME
    )
    X = apply_scaler(X, feature_mean, feature_std)

    fusion_head = build_fusion_head(
        input_dim=X.shape[1], hidden_dim=config["fusion"]["hidden_dim"],
        num_classes=len(classes),
    )
    load_checkpoint_for_eval(fusion_head, checkpoint, device=device)

    loader = DataLoader(TensorDataset(X, y), batch_size=config["fusion"]["batch_size"])
    y_true, y_pred, y_probs = _classify_loader(fusion_head, loader, list(classes), device)
    report = classification_report(y_true, y_pred, y_probs, list(classes))
    _save_classification_report("fusion", report, list(classes), report_dir)
    return report


def _save_classification_report(name, report, classes, report_dir):
    """Write a classification report's JSON and confusion-matrix plot.

    Args:
        name (str): Model name, used for both output files' stems.
        report (dict): `src.evaluation.metrics.classification_report`'s
            output.
        classes (list[str]): Class names, in `report`'s matrix order.
        report_dir (str | pathlib.Path): Directory to write to.

    Returns:
        None.
    """
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    serializable = dict(report)
    serializable["confusion_matrix"] = report["confusion_matrix"].tolist()
    with open(report_dir / f"{name}_eval_report.json", "w") as handle:
        json.dump(serializable, handle, indent=2)

    _plot_confusion_matrix(
        report["confusion_matrix"], classes, f"{name} confusion matrix",
        report_dir / f"{name}_confusion_matrix.png",
    )


def _evaluate_segmentation(config, samples, checkpoint, device, split, report_dir):
    """Evaluate the Ticket 03 U-Net's mean Dice score and save an
    image/ground-truth/prediction overlay grid.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`segmentation`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to `split` and to `segmentation.lesion_classes` here).
        checkpoint (str | pathlib.Path): Path to a U-Net `best.pt`.
        device (str): torch device string.
        split (str): Which split to evaluate (e.g. "test").
        report_dir (str | pathlib.Path): Directory the overlay plot is
            written to.

    Returns:
        dict: {"mean_dice": float}.
    """
    lesion_classes = config["segmentation"]["lesion_classes"]
    image_size = tuple(config["data"]["image_size"])
    dataset = AdapterSegmentationDataset(samples, split, lesion_classes, image_size)
    loader = DataLoader(dataset, batch_size=config["segmentation"]["batch_size"])

    model = build_unet_segmentation_model(
        channels=tuple(config["segmentation"]["unet_channels"]),
        strides=tuple(config["segmentation"]["unet_strides"]),
    )
    load_checkpoint_for_eval(model, checkpoint, device=device)

    dice_scores = []
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            dice_scores.append(1 - dice_loss(model(images), masks).item())
    mean_dice = sum(dice_scores) / len(dice_scores)

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    _plot_segmentation_overlays(model, dataset, device, report_dir / "segmentation_overlays.png")

    return {"mean_dice": mean_dice}


def _plot_segmentation_overlays(model, dataset, device, output_path, num_examples=3):
    """Save an (image, ground truth, prediction) grid for a few samples.

    Args:
        model (torch.nn.Module): U-Net in eval mode on `device`.
        dataset (torch.utils.data.Dataset): Yields (image, mask) tensors.
        device (str): torch device string.
        output_path (str | pathlib.Path): PNG path to save to.
        num_examples (int): Number of samples to plot, capped at
            `len(dataset)`.

    Returns:
        None.
    """
    num_examples = min(num_examples, len(dataset))
    if num_examples == 0:
        return

    fig, axes = plt.subplots(num_examples, 3, figsize=(9, 3 * num_examples), squeeze=False)
    for row in range(num_examples):
        image_tensor, mask_tensor = dataset[row]
        with torch.no_grad():
            logits = model(image_tensor.unsqueeze(0).to(device))
            pred_mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu()

        axes[row][0].imshow(image_tensor[0], cmap="gray")
        axes[row][0].set_title("image")
        axes[row][1].imshow(mask_tensor[0], cmap="gray")
        axes[row][1].set_title("ground truth")
        axes[row][2].imshow(pred_mask, cmap="gray")
        axes[row][2].set_title("predicted")
        for col in range(3):
            axes[row][col].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def run_evaluation(
    config, manifest_path, model, checkpoint, device="cpu", split="test",
    report_dir=DEFAULT_REPORT_DIR,
):
    """Evaluate one trained Phase 1 BUSI model on a held-out split.

    Args:
        config (dict): Parsed BUSI config (e.g. from config/busi_config.
            yaml).
        manifest_path (str | pathlib.Path): Path to a manifest.csv written
            by `scripts.preprocess.run_preprocess`.
        model (str): One of "classifier", "segmentation", "fusion".
        checkpoint (str | pathlib.Path): Path to that model's `best.pt`.
        device (str): torch device string.
        split (str): Which split to evaluate.
        report_dir (str | pathlib.Path): Directory report/plot files are
            written to.

    Returns:
        dict: For "classifier"/"fusion", `src.evaluation.metrics.
        classification_report`'s output; for "segmentation",
        {"mean_dice": float}.

    Raises:
        ValueError: If `model` is not one of the supported names.
        FileNotFoundError: If `model` is "fusion" and no classifier
            checkpoint exists yet.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")

    samples = load_manifest(manifest_path)
    if model == "classifier":
        return _evaluate_classifier(config, samples, checkpoint, device, split, report_dir)
    if model == "segmentation":
        return _evaluate_segmentation(config, samples, checkpoint, device, split, report_dir)
    return _evaluate_fusion(config, samples, checkpoint, device, split, report_dir)


def main():
    """CLI entry point: parse args, load the BUSI config, and evaluate.

    Returns:
        None. Prints the report as JSON.
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained Phase 1 BUSI model.")
    parser.add_argument("--config", default="config/busi_config.yaml")
    parser.add_argument("--manifest", default="data/processed/busi/manifest.csv")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    report = run_evaluation(
        config, args.manifest, model=args.model, checkpoint=args.checkpoint,
        device=args.device, split=args.split,
    )
    print(json.dumps(report, default=lambda value: value.tolist(), indent=2))


if __name__ == "__main__":
    main()
