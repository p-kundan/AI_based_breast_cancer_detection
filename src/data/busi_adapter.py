"""BUSI Dataset Adapter (see GLOSSARY.md): maps BUSI's folder-per-class,
multi-mask file layout onto the common image/mask/label/split interface, via
a Duplicate-Aware Split (ADR-0001) that keeps every image in a Duplicate
Cluster in the same train/val/test split.

Flow:
[Input: raw_dir/<label>/<label> (<n>).png + <label> (<n>)_mask[_i].png]
        │
        ▼
[load_busi_dataset]
  ├─ mask file(s) found ──► _merge_masks ──► (H, W) uint8 mask, union of masks
  └─ no mask (normal)    ──► np.zeros       ──► (H, W) uint8 all-zero mask
        │
        ▼
[list[BusiSample(image_path, mask:(H,W) uint8, label:str, split:None)]]
        │
        ▼
[_cluster_by_hash] ──► list[list[int]]  (one index-list per Duplicate Cluster)
        │
        ▼
[_assign_splits]  shuffle clusters per class (seed) → cumulative 70/15/15
        │
        ▼
[Output: list[BusiSample(..., split: "train"|"val"|"test")]]

Caller-driven, independent of the above (not wired into load_busi_dataset):
[(H, W) image array + (H, W) mask array] ──resize_image_and_mask──►
    [(size[1], size[0]) image, bilinear] + [(size[1], size[0]) mask, nearest]

[list[BusiSample]] ──save_manifest──► [output_dir/manifest.csv +
    output_dir/masks/<label>/<stem>_mask.png] ──load_manifest──►
    [list[BusiSample]], so scripts/train.py, evaluate.py and predict.py can
    reuse one Duplicate-Aware Split without re-hashing the raw dataset.
"""

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass
class BusiSample:
    """One Dataset Adapter record for a single BUSI image.

    Attributes:
        image_path (pathlib.Path): Path to the source image PNG.
        mask (np.ndarray): Shape (H, W), dtype uint8. The image's merged
            lesion mask, or an all-zero mask synthesized for `normal`.
        label (str): Class name, taken from the image's parent folder
            (e.g. "benign", "malignant", "normal").
        split (str): One of "train", "val", "test", assigned by the
            Duplicate-Aware Split; None until `_assign_splits` runs.
    """

    image_path: Path
    mask: np.ndarray
    label: str
    split: str


def _merge_masks(mask_paths):
    """Union an image's mask files into a single binary mask.

    Args:
        mask_paths (list[pathlib.Path]): One or more mask PNGs for the same
            image, each convertible to shape (H, W) (grayscale, RGB, or
            RGBA source files are all accepted), lesion pixels nonzero.

    Returns:
        np.ndarray: Shape (H, W), dtype uint8 — the pixel-wise union (max)
        of every mask in mask_paths.

    Raises:
        FileNotFoundError: If a path in mask_paths does not exist.
        ValueError: If the mask files have mismatched (H, W) shapes
            (propagated from numpy when combining them with np.maximum).
    """
    merged = None
    for mask_path in mask_paths:
        mask = np.array(Image.open(mask_path).convert("L"))
        merged = mask if merged is None else np.maximum(merged, mask)
    return merged


def _average_hash(image_path, hash_size=8):
    """Compute the perceptual hash used to detect Duplicate Clusters.

    Args:
        image_path (pathlib.Path): Path to a BUSI image PNG.
        hash_size (int): Side length of the downscaled grayscale grid the
            hash is computed from; the hash has hash_size * hash_size bits.

    Returns:
        tuple[bool, ...]: Length hash_size * hash_size. Two images with an
        identical tuple are treated as the same Duplicate Cluster.

    Raises:
        FileNotFoundError: If image_path does not exist.
    """
    image = Image.open(image_path).convert("L").resize((hash_size, hash_size))
    arr = np.array(image, dtype=np.float64)
    bits = arr > arr.mean()
    return tuple(bits.flatten().tolist())


def _cluster_by_hash(samples):
    """Group sample indices into Duplicate Clusters by exact hash match.

    Args:
        samples (list[BusiSample]): Adapter records awaiting split
            assignment; each sample's image_path is hashed.

    Returns:
        list[list[int]]: One list of indices into samples per Duplicate
        Cluster (every sample in a cluster shares the same average hash).
    """
    clusters = defaultdict(list)
    for index, sample in enumerate(samples):
        image_hash = _average_hash(sample.image_path)
        clusters[image_hash].append(index)
    return list(clusters.values())


def _assign_splits(samples, clusters, seed):
    """Perform the Duplicate-Aware Split: assign whole Duplicate Clusters to
    train/val/test, stratified by class label, so no cluster is split across
    train/val/test boundaries (ADR-0001).

    Args:
        samples (list[BusiSample]): Mutated in place — each sample's .split
            attribute is set to "train", "val", or "test".
        clusters (list[list[int]]): Duplicate Clusters from _cluster_by_hash,
            as lists of indices into samples.
        seed (int): Random seed for the per-class cluster shuffle; the same
            seed reproduces the same split assignment.

    Returns:
        None. samples is mutated in place.
    """
    clusters_by_label = defaultdict(list)
    for cluster in clusters:
        label = samples[cluster[0]].label
        clusters_by_label[label].append(cluster)

    for label, label_clusters in clusters_by_label.items():
        rng = random.Random(seed)
        rng.shuffle(label_clusters)

        total = sum(len(cluster) for cluster in label_clusters)
        train_boundary = total * SPLIT_RATIOS["train"]
        val_boundary = train_boundary + total * SPLIT_RATIOS["val"]

        running = 0
        for cluster in label_clusters:
            running += len(cluster)
            if running <= train_boundary:
                split = "train"
            elif running <= val_boundary:
                split = "val"
            else:
                split = "test"
            for index in cluster:
                samples[index].split = split


def resize_image_and_mask(image, mask, size):
    """Resize an image/mask pair with matching geometric transforms.

    Args:
        image (np.ndarray): Shape (H, W), any dtype PIL can load.
        mask (np.ndarray): Shape (H, W), dtype uint8, aligned with image.
        size (tuple[int, int]): Target (width, height) in pixels.

    Returns:
        tuple[np.ndarray, np.ndarray]: (resized_image, resized_mask), each
        shape (size[1], size[0]). resized_image uses bilinear interpolation;
        resized_mask uses nearest-neighbor so it stays binary (no
        interpolated gray values).
    """
    resized_image = np.array(Image.fromarray(image).resize(size, Image.BILINEAR))
    resized_mask = np.array(Image.fromarray(mask).resize(size, Image.NEAREST))
    return resized_image, resized_mask


def load_busi_dataset(raw_dir, seed=42):
    """Load a BUSI Dataset Adapter's samples from raw_dir.

    Args:
        raw_dir (str | pathlib.Path): Root directory with one subfolder per
            class (e.g. benign/malignant/normal), each containing
            "<label> (<n>).png" images and optional
            "<label> (<n>)_mask[_i].png" mask files.
        seed (int): Random seed for the Duplicate-Aware Split's per-class
            cluster shuffle.

    Returns:
        list[BusiSample]: One record per image, with a merged (or
        synthesized all-zero, for `normal`) (H, W) uint8 mask and a
        "train"/"val"/"test" split assignment.

    Raises:
        FileNotFoundError: If raw_dir does not exist.
    """
    raw_dir = Path(raw_dir)
    samples = []
    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        label = class_dir.name
        for image_path in sorted(class_dir.glob("*.png")):
            if "_mask" in image_path.name:
                continue
            mask_paths = sorted(class_dir.glob(f"{image_path.stem}_mask*.png"))
            if mask_paths:
                mask = _merge_masks(mask_paths)
            else:
                image_shape = np.array(Image.open(image_path).convert("L")).shape
                mask = np.zeros(image_shape, dtype=np.uint8)
            samples.append(
                BusiSample(image_path=image_path, mask=mask, label=label, split=None)
            )

    clusters = _cluster_by_hash(samples)
    _assign_splits(samples, clusters, seed)
    return samples


def save_manifest(samples, output_dir):
    """Persist a split-assigned Dataset Adapter's samples to output_dir.

    Lets scripts/preprocess.py cache `load_busi_dataset`'s mask-merge and
    Duplicate-Aware Split work once, so scripts/train.py, evaluate.py, and
    predict.py can reuse the exact same split via `load_manifest` without
    re-hashing the raw dataset on every run.

    Args:
        samples (list[BusiSample]): Split-assigned samples, as returned by
            `load_busi_dataset`.
        output_dir (str | pathlib.Path): Directory the manifest and merged
            masks are written to; created (with parents) if missing.

    Returns:
        pathlib.Path: Path to the written output_dir/manifest.csv.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"

    with open(manifest_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "mask_path", "label", "split"])
        for sample in samples:
            mask_dir = output_dir / "masks" / sample.label
            mask_dir.mkdir(parents=True, exist_ok=True)
            mask_path = mask_dir / f"{sample.image_path.stem}_mask.png"
            Image.fromarray(sample.mask).save(mask_path)
            writer.writerow(
                [str(sample.image_path), str(mask_path), sample.label, sample.split]
            )

    return manifest_path


def load_manifest(manifest_path):
    """Load a Dataset Adapter's samples back from `save_manifest`'s output.

    Args:
        manifest_path (str | pathlib.Path): Path to a manifest.csv written
            by `save_manifest`.

    Returns:
        list[BusiSample]: One record per manifest row, in file order, with
        `.mask` re-loaded from its persisted PNG.

    Raises:
        FileNotFoundError: If manifest_path or one of its referenced mask
            PNGs does not exist.
    """
    samples = []
    with open(manifest_path, newline="") as handle:
        for row in csv.DictReader(handle):
            mask = np.array(Image.open(row["mask_path"]).convert("L"))
            samples.append(
                BusiSample(
                    image_path=Path(row["image_path"]),
                    mask=mask,
                    label=row["label"],
                    split=row["split"],
                )
            )
    return samples
