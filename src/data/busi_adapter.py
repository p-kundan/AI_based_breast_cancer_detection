import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass
class BusiSample:
    image_path: Path
    mask: np.ndarray
    label: str
    split: str


def _merge_masks(mask_paths):
    merged = None
    for mask_path in mask_paths:
        mask = np.array(Image.open(mask_path))
        merged = mask if merged is None else np.maximum(merged, mask)
    return merged


def _average_hash(image_path, hash_size=8):
    image = Image.open(image_path).convert("L").resize((hash_size, hash_size))
    arr = np.array(image, dtype=np.float64)
    bits = arr > arr.mean()
    return tuple(bits.flatten().tolist())


def _cluster_by_hash(samples):
    clusters = defaultdict(list)
    for index, sample in enumerate(samples):
        image_hash = _average_hash(sample.image_path)
        clusters[image_hash].append(index)
    return list(clusters.values())


def _assign_splits(samples, clusters, seed):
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
    resized_image = np.array(Image.fromarray(image).resize(size, Image.BILINEAR))
    resized_mask = np.array(Image.fromarray(mask).resize(size, Image.NEAREST))
    return resized_image, resized_mask


def load_busi_dataset(raw_dir, seed=42):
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
                image_shape = np.array(Image.open(image_path)).shape
                mask = np.zeros(image_shape, dtype=np.uint8)
            samples.append(
                BusiSample(image_path=image_path, mask=mask, label=label, split=None)
            )

    clusters = _cluster_by_hash(samples)
    _assign_splits(samples, clusters, seed)
    return samples
