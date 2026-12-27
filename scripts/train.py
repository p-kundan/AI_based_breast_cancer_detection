"""
[Input: config/busi_config.yaml, data/processed/busi/manifest.csv, --model]
        │
        ▼
[load_manifest ──► list[BusiSample]]
        │
        ├─ classifier   ──► AdapterClassificationDataset ──► ResNet18 ──►
        │                   weighted cross-entropy ──► Trainer.fit
        ├─ segmentation ──► AdapterSegmentationDataset ──► MONAI UNet ──►
        │                   train_unet (Dice loss)
        └─ fusion       ──► frozen classifier checkpoint + RadiomicsExtractor
                            ──► build_fusion_features ──► fit_scaler/apply_scaler
                            ──► fusion head ──► Trainer.fit
        │
        ▼
[Output: <model>/checkpoint_dir/best.pt (+ feature_scaler.pt for fusion),
         log_dir/<model>_history.json, report_dir/<model>_training_curve.png]
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.busi_adapter import load_manifest
from src.data.classification_dataset import AdapterClassificationDataset
from src.data.segmentation_dataset import AdapterSegmentationDataset
from src.evaluation.metrics import macro_f1_score, malignant_recall
from src.fusion_classifier.dataset import build_fusion_features
from src.models.classifier import build_resnet18_classifier
from src.models.fusion_head import build_fusion_head
from src.models.unet import build_unet_segmentation_model
from src.radiomics_engine.extractor import RadiomicsExtractor
from src.segmentation.training import train_unet
from src.training.class_weighting import build_class_weighted_cross_entropy
from src.training.trainer import Trainer
from src.utils.checkpoints import load_checkpoint_for_eval
from src.utils.config import load_yaml_config
from src.utils.feature_scaling import apply_scaler, fit_scaler, save_scaler
from src.utils.seeding import set_global_seed

DEFAULT_LOG_DIR = Path("outputs/logs")
DEFAULT_REPORT_DIR = Path("outputs/reports")
MODELS = ("classifier", "segmentation", "fusion")
FEATURE_SCALER_FILENAME = "feature_scaler.pt"


def _recall_then_macro_f1(classes, malignant_label="malignant", min_recall=0.5):
    """Build a checkpoint-selection metric: a malignant-recall floor,
    then macro-F1 among the epochs that clear it.

    The spec's chosen checkpoint metric (malignant-class recall alone)
    has a ceiling effect: recall caps at 1.0, so once some epoch hits it
    — even a barely-trained one that gets there by predicting the
    minority class indiscriminately — `Trainer`'s strict `score >
    best_score` comparison can never let a later, better-calibrated epoch
    replace it, because macro-F1 is only logged for context, never
    consulted. Making recall dominant by scaling it (e.g. `recall * 1000
    + macro_f1`) does not fix this: a degenerate epoch that reaches the
    trivial `recall == 1.0` by predicting the minority class almost
    everywhere still outranks every later epoch, since real training
    naturally trades that trivial perfect recall for a lower, more
    realistic one as it learns to also get the majority class right —
    and under a dominant-recall scheme, any recall below 1.0 loses no
    matter how much better its macro-F1 is. That was observed on a real
    training run: epoch 0's indiscriminate "mostly malignant" collapse
    got recall 1.0 and stayed "best" through 30 epochs of genuine
    learning that settled at a lower, but far-better-calibrated, recall.

    The fix is to stop treating recall as continuously dominant and use
    it as a floor instead: any epoch whose malignant recall is at least
    `min_recall` is "clinically acceptable", and among those, the one
    with the best macro-F1 wins outright, regardless of exactly how much
    higher another acceptable epoch's recall was. An epoch that does not
    clear the floor is ranked below every epoch that does, by its raw
    recall. This stays entirely inside this script: it does not change
    `Trainer`'s comparison logic or its contract.

    Args:
        classes (list[str]): Class names, passed through to
            `macro_f1_score`.
        malignant_label (str): The label value identifying the malignant
            class, passed through to `malignant_recall`.
        min_recall (float): The malignant-recall floor an epoch must
            clear to be ranked by macro-F1 instead of by raw recall.

    Returns:
        Callable[[list[str], list[str]], float]: A `checkpoint_metric_fn`
        for `src.training.trainer.Trainer`.
    """

    def score(y_true, y_pred):
        recall = malignant_recall(y_true, y_pred, malignant_label=malignant_label)
        if recall < min_recall:
            return recall
        return 1.0 + macro_f1_score(y_true, y_pred, classes)

    return score


def _write_history(name, history, metric_key, log_dir, report_dir):
    """Persist one model's per-epoch training history as JSON plus a line
    plot of its checkpoint-selection metric, for a quick visual sanity
    check of training without re-running anything.

    Args:
        name (str): Model name, used for both output files' stems.
        history (list[dict]): Per-epoch records, each containing
            `metric_key` (e.g. "checkpoint_metric" or "val_dice").
        metric_key (str): Key in each `history` record to plot.
        log_dir (str | pathlib.Path): Directory `<name>_history.json` is
            written to.
        report_dir (str | pathlib.Path): Directory
            `<name>_training_curve.png` is written to.

    Returns:
        None.
    """
    log_dir = Path(log_dir)
    report_dir = Path(report_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    with open(log_dir / f"{name}_history.json", "w") as handle:
        json.dump(history, handle, indent=2)

    epochs = [record["epoch"] for record in history]
    values = [record[metric_key] for record in history]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, values, marker="o")
    plt.xlabel("epoch")
    plt.ylabel(metric_key)
    plt.title(f"{name} training: {metric_key} per epoch")
    plt.tight_layout()
    plt.savefig(report_dir / f"{name}_training_curve.png", dpi=150)
    plt.close()


def _train_classifier(config, samples, device, log_dir, report_dir):
    """Train the Ticket 02 ResNet18 classifier.

    Args:
        config (dict): Parsed BUSI config, providing `model`/`training`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to train/val here).
        device (str): torch device string.
        log_dir (str | pathlib.Path): Directory training history JSON is
            written to.
        report_dir (str | pathlib.Path): Directory the training-curve
            plot is written to.

    Returns:
        list[dict]: Per-epoch history, as `src.training.trainer.Trainer.
        fit` returns.
    """
    classes = config["model"]["classes"]
    image_size = tuple(config["data"]["image_size"])
    train_ds = AdapterClassificationDataset(samples, "train", classes, image_size)
    val_ds = AdapterClassificationDataset(samples, "val", classes, image_size)

    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = build_resnet18_classifier(
        num_classes=len(classes),
        pretrained=config["model"]["pretrained"],
        seed=config["seed"],
    )
    train_labels = [sample.label for sample in samples if sample.split == "train"]
    criterion = build_class_weighted_cross_entropy(train_labels, classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        classes=classes,
        checkpoint_metric_fn=_recall_then_macro_f1(classes),
        checkpoint_dir=config["training"]["checkpoint_dir"],
        device=device,
        seed=config["seed"],
    )
    history = trainer.fit(train_loader, val_loader, epochs=config["training"]["epochs"])
    _write_history("classifier", history, "checkpoint_metric", log_dir, report_dir)
    return history


def _train_segmentation(config, samples, device, log_dir, report_dir):
    """Train the Ticket 03 MONAI U-Net on benign/malignant lesion masks.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`segmentation`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to train/val and to `segmentation.lesion_classes` here).
        device (str): torch device string.
        log_dir (str | pathlib.Path): Directory training history JSON is
            written to.
        report_dir (str | pathlib.Path): Directory the training-curve
            plot is written to.

    Returns:
        list[dict]: Per-epoch history, as `src.segmentation.training.
        train_unet` returns.
    """
    lesion_classes = config["segmentation"]["lesion_classes"]
    image_size = tuple(config["data"]["image_size"])
    train_ds = AdapterSegmentationDataset(samples, "train", lesion_classes, image_size)
    val_ds = AdapterSegmentationDataset(samples, "val", lesion_classes, image_size)

    batch_size = config["segmentation"]["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = build_unet_segmentation_model(
        channels=tuple(config["segmentation"]["unet_channels"]),
        strides=tuple(config["segmentation"]["unet_strides"]),
        seed=config["seed"],
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["segmentation"]["learning_rate"]
    )

    history = train_unet(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        checkpoint_dir=config["segmentation"]["checkpoint_dir"],
        epochs=config["segmentation"]["epochs"],
        device=device,
        seed=config["seed"],
    )
    _write_history("segmentation", history, "val_dice", log_dir, report_dir)
    return history


def _load_frozen_classifier(config, device):
    """Load the Ticket 02 classifier checkpoint, frozen, for fusion-stage
    embedding extraction.

    Args:
        config (dict): Parsed BUSI config, providing `model`/`training`.
        device (str): torch device string.

    Returns:
        torch.nn.Module: The classifier in eval mode on `device`, weights
        loaded from `training.checkpoint_dir/best.pt`.

    Raises:
        FileNotFoundError: If no classifier checkpoint exists yet — the
            classifier must be trained (`--model classifier`) before the
            fusion stage can run.
    """
    checkpoint_path = Path(config["training"]["checkpoint_dir"]) / "best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No classifier checkpoint at {checkpoint_path}; run "
            "`--model classifier` before `--model fusion`."
        )
    classifier = build_resnet18_classifier(
        num_classes=len(config["model"]["classes"]), pretrained=False
    )
    return load_checkpoint_for_eval(classifier, checkpoint_path, device=device)


def _train_fusion(config, samples, device, log_dir, report_dir):
    """Train the Ticket 05 fusion head on frozen CNN embeddings + radiomics
    features (two-stage: embeddings/features assembled first, then the
    head is trained via the generic `Trainer`).

    The concatenated feature vector mixes CNN-embedding values (roughly
    unit scale) with raw radiomics statistics (wildly different numeric
    ranges across shape/first-order/GLCM features); standardizing it
    (fit on train, applied to train/val identically) keeps Adam's updates
    well-scaled. The fitted mean/std are persisted next to the checkpoint
    so `scripts.evaluate.run_evaluation` reuses the exact same train-fitted
    statistics on the test split, never refitting on it.

    Args:
        config (dict): Parsed BUSI config, providing `data`/`radiomics`/
            `fusion`/`model`/`training`.
        samples (list): Dataset Adapter samples (any split mix; filtered
            to train/val and to `fusion.classes` here).
        device (str): torch device string.
        log_dir (str | pathlib.Path): Directory training history JSON is
            written to.
        report_dir (str | pathlib.Path): Directory the training-curve
            plot is written to.

    Returns:
        list[dict]: Per-epoch history, as `src.training.trainer.Trainer.
        fit` returns.

    Raises:
        FileNotFoundError: If no classifier checkpoint exists yet.
    """
    classifier = _load_frozen_classifier(config, device)
    extractor = RadiomicsExtractor(params_file=config["radiomics"]["params_file"])
    classes = tuple(config["fusion"]["classes"])
    image_size = tuple(config["data"]["image_size"])

    train_samples = [sample for sample in samples if sample.split == "train"]
    val_samples = [sample for sample in samples if sample.split == "val"]
    X_train, y_train, _ = build_fusion_features(
        classifier, extractor, train_samples, classes=classes,
        image_size=image_size, device=device,
    )
    X_val, y_val, _ = build_fusion_features(
        classifier, extractor, val_samples, classes=classes,
        image_size=image_size, device=device,
    )

    feature_mean, feature_std = fit_scaler(X_train)
    X_train = apply_scaler(X_train, feature_mean, feature_std)
    X_val = apply_scaler(X_val, feature_mean, feature_std)
    save_scaler(
        feature_mean, feature_std,
        Path(config["fusion"]["checkpoint_dir"]) / FEATURE_SCALER_FILENAME,
    )

    batch_size = config["fusion"]["batch_size"]
    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size)

    fusion_head = build_fusion_head(
        input_dim=X_train.shape[1],
        hidden_dim=config["fusion"]["hidden_dim"],
        num_classes=len(classes),
        seed=config["seed"],
    )
    optimizer = torch.optim.Adam(
        fusion_head.parameters(), lr=config["fusion"]["learning_rate"]
    )

    trainer = Trainer(
        model=fusion_head,
        optimizer=optimizer,
        criterion=torch.nn.CrossEntropyLoss(),
        classes=list(classes),
        checkpoint_metric_fn=_recall_then_macro_f1(list(classes)),
        checkpoint_dir=config["fusion"]["checkpoint_dir"],
        device=device,
        seed=config["seed"],
    )
    history = trainer.fit(train_loader, val_loader, epochs=config["fusion"]["epochs"])
    _write_history("fusion", history, "checkpoint_metric", log_dir, report_dir)
    return history


def run_training(
    config,
    manifest_path,
    model="all",
    device="cpu",
    log_dir=DEFAULT_LOG_DIR,
    report_dir=DEFAULT_REPORT_DIR,
):
    """Train one or all of the Phase 1 BUSI models from a cached manifest.

    Args:
        config (dict): Parsed BUSI config (e.g. from config/busi_config.
            yaml).
        manifest_path (str | pathlib.Path): Path to a manifest.csv written
            by `scripts.preprocess.run_preprocess`.
        model (str): One of "classifier", "segmentation", "fusion", "all".
            "all" trains classifier, then segmentation, then fusion (which
            depends on the classifier's checkpoint), in that order.
        device (str): torch device string.
        log_dir (str | pathlib.Path): Directory each trained model's
            history JSON is written to.
        report_dir (str | pathlib.Path): Directory each trained model's
            training-curve plot is written to.

    Returns:
        dict[str, list[dict]]: One entry per model actually trained,
        mapping its name to its per-epoch history.

    Raises:
        ValueError: If `model` is not one of the supported names.
        FileNotFoundError: If `model` is "fusion" (or "all") and no
            classifier checkpoint exists yet.
    """
    if model not in MODELS + ("all",):
        raise ValueError(f"model must be one of {MODELS + ('all',)}, got {model!r}")

    set_global_seed(config["seed"])
    samples = load_manifest(manifest_path)

    to_run = MODELS if model == "all" else (model,)
    results = {}
    for name in to_run:
        if name == "classifier":
            results[name] = _train_classifier(config, samples, device, log_dir, report_dir)
        elif name == "segmentation":
            results[name] = _train_segmentation(config, samples, device, log_dir, report_dir)
        elif name == "fusion":
            results[name] = _train_fusion(config, samples, device, log_dir, report_dir)
    return results


def main():
    """CLI entry point: parse args, load the BUSI config, and train.

    Returns:
        None. Prints each trained model's final-epoch history record.
    """
    parser = argparse.ArgumentParser(description="Train a Phase 1 BUSI model.")
    parser.add_argument("--config", default="config/busi_config.yaml")
    parser.add_argument("--manifest", default="data/processed/busi/manifest.csv")
    parser.add_argument("--model", choices=MODELS + ("all",), default="all")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    results = run_training(config, args.manifest, model=args.model, device=args.device)
    for name, history in results.items():
        print(f"{name}: {history[-1]}")


if __name__ == "__main__":
    main()
