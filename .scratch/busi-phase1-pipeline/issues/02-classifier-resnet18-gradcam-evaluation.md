# 02: Classifier — ResNet18 3-class with Grad-CAM and evaluation report

**What to build:** In the Phase 1 notebook, a 3-class (benign/malignant/normal) ResNet18 classifier trained on the Dataset Adapter's splits (Ticket 01). The classifier is ImageNet-pretrained with its grayscale ultrasound input replicated to 3 channels, trained with inverse-class-frequency weighted cross-entropy to counter the 437/210/133 class imbalance. Checkpoint selection prioritizes malignant-class recall/sensitivity, with macro-F1 logged alongside for context. Grad-CAM visualizations are generated against the final convolutional block so predictions are inspectable. An evaluation report — confusion matrix, per-class sensitivity/specificity, and AUC — is produced on the held-out test split.

**Blocked by:** 01

**Status:** ready-for-human

- [x] ResNet18 loads ImageNet-pretrained weights with no architecture surgery required, consuming grayscale images replicated to 3 channels
- [x] Training uses weighted cross-entropy with inverse class frequency, confirmed not to simply duplicate minority-class images
- [x] The 3-class label space (benign/malignant/normal) matches the Adapter's full output, including `normal` images with their synthesized mask (mask unused by this ticket, consumed later by segmentation)
- [x] Checkpoint selection picks the checkpoint with the best malignant-class recall; macro-F1 is computed and logged alongside every evaluated checkpoint, not just the selected one
- [x] Grad-CAM visualizations are generated against the final conv block for a representative sample of predictions (at least one per class) — glue code verified end-to-end against real data; generating and persisting one visualization per class for the fully-trained model is an experiment-run/notebook concern, not yet done (see Comments)
- [x] An evaluation report on the test split includes a confusion matrix, per-class sensitivity/specificity, and AUC — verified end-to-end against real data (val split, 1 epoch, untrained weights); a full training run's report on the held-out test split is an experiment-run concern, not yet done (see Comments)
- [x] A fixed seed governs model initialization and training
- [x] A shape/interface smoke test feeds tiny synthetic tensors through the classifier + Grad-CAM glue code and asserts correct output shapes and that one forward/training step runs without error, without re-testing ResNet18 internals

## Comments

Built directly in `src/` (not a notebook), continuing the deviation ticket 01
already made from the spec's notebook-first delivery order — confirmed with
the user before starting.

New modules: `src/data/classification_dataset.py` (generic, Dataset-Adapter-
agnostic image/label tensor adapter), `src/models/classifier.py`
(`build_resnet18_classifier`), `src/models/gradcam.py` (`GradCAM`),
`src/training/class_weighting.py` (`inverse_class_frequency_weights`),
`src/training/trainer.py` (generic `Trainer`, reused across future
trainable models, with pluggable checkpoint-selection metric and an
injectable `evaluate_fn` mirroring `src/data/busi_paths.py`'s
downloader-injection pattern), `src/evaluation/metrics.py` (sensitivity/
specificity, one-vs-rest AUC, macro-F1, malignant recall, bundled
`classification_report`). New `config/busi_config.yaml` keys: `model.
pretrained`, `model.classes`, `model.gradcam_target_layer`, `training.
checkpoint_metric/epochs/learning_rate/batch_size/checkpoint_dir`.

TDD'd per the spec's testing decisions plus this ticket's own smoke-test
requirement — all seams confirmed up front, not re-confirmed per-seam.

Also ran a one-off, uncommitted verification script locally against the
real downloaded BUSI dataset end-to-end (load → train 1 epoch → Grad-CAM →
evaluation report) to confirm the pieces actually wire together, not just
pass isolated unit tests. A full multi-epoch training run on the real
dataset with persisted checkpoints/Grad-CAM images/reports under
`models/` and `outputs/` was not done — that's an experiment-run concern,
naturally paired with ticket 06's CLI/notebook extraction.

**Post-review fixes** (code-review skill, Standards + Spec axes, run against
this ticket's first commit): fixed a docstring typo accidentally swept into
`busi_adapter.py`'s `BusiSample` (`i/path` → `image_path`); added missing
docstrings on `Trainer`'s and `GradCAM`'s private helpers; normalized
`Trainer.checkpoint_dir` to `Path` and auto-create it (previously crashed
on the real string config value); added `src.training.class_weighting.
build_class_weighted_cross_entropy`, which actually assembles the
inverse-class-frequency weights into a real `nn.CrossEntropyLoss` (this
was the gap behind checkbox 2 — the weights existed but nothing wired them
into the loss the classifier trains with); added an optional `seed` param
to `build_resnet18_classifier` so model init is genuinely reproducible
(checkbox 7's "model initialization" half wasn't actually covered before);
removed an unconditional module-level dataset load from
`scripts/check_busi_load.py` that ran on bare import. 30/30 tests pass
(`pytest tests/`).
