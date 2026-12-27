"""
[Input: classifier (trained Ticket 02 model, frozen), radiomics_extractor
        (Ticket 04's RadiomicsExtractor-like, .extract(image, mask)),
        samples (list of objects with .image_path/.mask/.label/.split, from
        any Dataset Adapter), classes (tuple[str]), image_size, device]
        │
        ▼
[filter to benign/malignant only (ADR-0002: `normal` has no lesion ROI)]
        │
        ▼
[extract_lesion_features ──► radiomics dict per kept sample]
[PIL grayscale load+resize+3-channel replicate ──► extract_penultimate_embeddings,
 batched, frozen CNN]
        │
        ▼
[per sample: concatenate [cnn_embedding | radiomics_vector], radiomics_vector
 ordered by the first sample's sorted feature names]
        │
        ▼
[Output: (X: (N, embedding_dim + n_radiomics_features) float tensor,
          y: (N,) long tensor of indices into classes,
          feature_names: list[str])]
"""

import numpy as np
import torch
from PIL import Image

from src.fusion_classifier.embeddings import extract_penultimate_embeddings
from src.radiomics_engine.dataset import extract_lesion_features

LESION_CLASSES = ("benign", "malignant")


def build_fusion_features(
    classifier,
    radiomics_extractor,
    samples,
    classes=LESION_CLASSES,
    image_size=(224, 224),
    device="cpu",
    batch_size=32,
):
    """Assemble the fusion classifier's stage-one concatenated features.

    Stage one of the fusion classifier's two-stage training (Ticket 05):
    gathers the Ticket 02 classifier's frozen penultimate-layer embeddings
    and the Ticket 04 radiomics feature vectors for every benign/malignant
    image, then concatenates them per sample. Stage two (training the
    fusion head on this output) is left to the caller, which can feed `X`/
    `y` into a `torch.utils.data.TensorDataset` and
    `src.training.trainer.Trainer` directly.

    Args:
        classifier (torch.nn.Module): Trained classifier whose frozen
            penultimate-layer embedding is extracted (e.g.
            `src.models.classifier.build_resnet18_classifier`'s output).
        radiomics_extractor: Any object exposing `.extract(image, mask) ->
            dict[str, float]` (e.g. `src.radiomics_engine.extractor.
            RadiomicsExtractor`).
        samples (list): Dataset Adapter samples, each with `.image_path`
            (path-like), `.mask` ((H, W) uint8 np.ndarray), `.label` (str).
        classes (tuple[str]): Only samples whose `.label` is in `classes`
            are kept (benign/malignant by default, per ADR-0002); also
            fixes the returned label indices' order.
        image_size (tuple[int, int]): Target (width, height) in pixels
            the classifier's input is resized to.
        device (str): torch device string to run the classifier's forward
            pass on.
        batch_size (int): Number of images per embedding-extraction batch.

    Returns:
        tuple[torch.Tensor, torch.Tensor, list[str]]: (X, y, feature_names).
        X has shape (N, embedding_dim + len(feature_names)), float32,
        the classifier's embedding followed by the radiomics feature
        vector for each kept sample. y has shape (N,), long, each
        sample's `.label`'s index in `classes`. feature_names is the
        radiomics feature name for each of X's trailing columns, taken
        from the first kept sample's feature dict keys, sorted for a
        deterministic column order. Empty ((0, 0), (0,), []) if no sample
        matches `classes`.

    Raises:
        FileNotFoundError: If a kept sample's image_path does not exist.
        ValueError: If a kept sample's mask has no foreground pixels
            (propagated from the radiomics extractor).
    """
    lesion_features = extract_lesion_features(
        radiomics_extractor, samples, lesion_classes=classes
    )
    if not lesion_features:
        return torch.empty((0, 0)), torch.empty((0,), dtype=torch.long), []

    feature_names = sorted(lesion_features[0][1].keys())

    image_tensors = []
    radiomics_rows = []
    labels = []
    for sample, features in lesion_features:
        image = Image.open(sample.image_path).convert("L").resize(
            image_size, Image.BILINEAR
        )
        array = np.array(image, dtype=np.float32) / 255.0
        image_tensors.append(torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1))
        radiomics_rows.append(
            torch.tensor([features[name] for name in feature_names], dtype=torch.float32)
        )
        labels.append(classes.index(sample.label))

    embeddings = []
    for start in range(0, len(image_tensors), batch_size):
        batch = torch.stack(image_tensors[start : start + batch_size])
        embeddings.append(extract_penultimate_embeddings(classifier, batch, device=device))
    embeddings = torch.cat(embeddings, dim=0)

    radiomics_matrix = torch.stack(radiomics_rows)
    X = torch.cat([embeddings, radiomics_matrix], dim=1)
    y = torch.tensor(labels, dtype=torch.long)
    return X, y, feature_names
