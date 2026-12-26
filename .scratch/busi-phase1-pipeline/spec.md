Status: ready-for-agent

# Phase 1 — BUSI Breast Ultrasound Pipeline

## Problem Statement

The project's goal is a PhD-worthy, multi-phase breast cancer imaging repository: 2D ultrasound now (BUSI), 2D mammography next (CBIS-DDSM), volumetric MRI after that. Right now there is no working pipeline at all — only scaffolding directories and a global config written for the mammography phase. Without a real Phase 1 implementation, there is nothing to demonstrate the central architectural claim of the repo (that swapping datasets across phases requires zero rewriting of core model logic), and no baseline result to show a reviewing supervisor. The BUSI dataset itself has two under-appreciated hazards — some images share more than one mask file, and roughly a fifth of the dataset consists of undocumented near-duplicate images — that will silently invalidate any result if handled naively.

## Solution

Build a single, config-driven Phase 1 pipeline for BUSI covering classification, segmentation, and radiomics-driven fusion classification, validated first end-to-end in one Colab/Kaggle notebook against the real downloaded dataset, then extracted into the project's modular `src/` structure and CLI scripts so Phase 2 and Phase 3 can plug in new **Dataset Adapters** without touching core model, training, or evaluation code.

## User Stories

1. As a researcher opening this repo for the first time, I want a single notebook that runs the entire Phase 1 pipeline end-to-end, so that I can verify the whole thing works before trusting any extracted module.
2. As a researcher running the notebook on Kaggle, I want the BUSI dataset to load from the natively attached Kaggle input path with no download step, so that I don't need to manage an API key I don't need there.
3. As a researcher running the same notebook on Colab, I want the dataset downloaded automatically via `kagglehub`, so that I don't have to manually upload files.
4. As a researcher, I want the pipeline to detect which environment it's running in and choose the right dataset path automatically, so that the same notebook works unmodified on either platform.
5. As a reviewer of this repo, I want BUSI images with multiple annotated lesion regions to have their masks merged into one binary mask, so that multi-region lesions aren't silently dropped or mistaken for separate samples.
6. As a reviewer of this repo, I want near-duplicate images detected and clustered before any split happens, so that I can trust that no test-set result is contaminated by an identical image seen during training.
7. As a reviewer of this repo, I want the train/val/test split performed on duplicate clusters rather than raw images, so that every image in a cluster lands in the same split.
8. As a reviewer of this repo, I want the split to be stratified by class label, so that the minority malignant class isn't starved out of validation or test.
9. As a researcher, I want `normal`-class images (which have no lesion) to load cleanly with a synthesized all-zero mask rather than crashing the pipeline, so that the dataloader doesn't need a special case.
10. As a researcher, I want the classifier trained as a 3-class task (benign/malignant/normal), so that the model reflects all three real-world categories BUSI provides.
11. As a researcher, I want the classifier's grayscale ultrasound input replicated to 3 channels, so that ImageNet-pretrained ResNet18 weights can be used without architecture surgery.
12. As a researcher, I want weighted cross-entropy loss applied during classifier training, so that the imbalanced class distribution (437/210/133) doesn't bias the model toward the majority class without duplicating any images.
13. As a researcher, I want Grad-CAM visualizations generated for classifier predictions, so that I can inspect which image regions drove each decision.
14. As a reviewer, I want the checkpoint-selection criterion to prioritize malignant-class recall (with macro-F1 logged alongside), so that the saved model reflects the asymmetric clinical cost of missing a malignant case.
15. As a researcher, I want a U-Net (via MONAI) trained to segment lesions in benign and malignant images only, so that the segmentation task isn't polluted by images with nothing to segment.
16. As a researcher, I want the segmentation loss computation to exclude `normal`-class images entirely (even though they carry a synthesized mask for tensor-shape consistency), so that training isn't misled by meaningless all-zero targets.
17. As a researcher, I want PyRadiomics feature extraction restricted to shape, first-order, and GLCM feature classes, so that the features are robust to ultrasound speckle noise rather than tuned for CT/MRI.
18. As a researcher, I want the PyRadiomics feature set configurable via its own parameters file, so that the restricted set can be widened later without touching extraction code.
19. As a researcher, I want radiomics feature extraction to run only on benign/malignant images (per ADR-0002), so that no extraction is attempted against a lesion that doesn't exist.
20. As a researcher, I want a fusion classifier that concatenates the CNN's penultimate-layer embedding with the PyRadiomics feature vector into a small MLP/logistic-regression head, so that I get a simple, debuggable combination of learned and handcrafted features.
21. As a researcher, I want the fusion classifier trained as a benign/malignant-only task (per ADR-0002), so that its label space matches what radiomics features can actually be computed for.
22. As a researcher, I want the fusion pipeline run as two stages — extract frozen CNN embeddings and precomputed radiomics features first, then train the fusion head on top — so that I don't need to backpropagate through the CNN a second time.
23. As a future Phase 2 developer, I want all BUSI-specific logic isolated behind a Dataset Adapter's common interface (image, mask, label, split assignment), so that adding a CBIS-DDSM adapter later requires no changes to classifier, segmentation, radiomics, fusion, training, or evaluation code.
24. As a future Phase 2/3 developer, I want model architecture definitions centralized in one models area, training loop logic centralized in one training area, and only genuinely segmentation-specific or fusion-specific logic kept in their own areas, so that the module boundaries stay meaningful as more datasets are added.
25. As a researcher, I want all paths, split ratios, image size, backbone choice, loss weighting, and radiomics feature scope defined in a BUSI-specific config file (alongside, not replacing, the existing global config), so that nothing is hardcoded and Phase 1 doesn't disturb Phase 2's mammography configuration.
26. As a researcher, I want a fixed random seed applied everywhere randomness occurs (split, model init, training), so that results are reproducible run to run.
27. As a researcher re-running this later, I want the notebook's logic eventually extracted into the project's modular `src/` packages and CLI scripts (matching the existing `scripts/preprocess.py` / `train.py` / `evaluate.py` / `predict.py` pattern), so that the pipeline isn't permanently locked inside a notebook.
28. As a maintainer, I want the Dataset Adapter's merge/dedup/split/mask-synthesis behavior covered by deterministic unit tests against a small synthetic fixture, so that this logic can be trusted without needing the real dataset present in CI.
29. As a maintainer, I want a lightweight interface/shape test for each model-bearing module (classifier+Grad-CAM, U-Net, radiomics extractor, fusion head), so that glue-code regressions are caught without re-testing the underlying library internals.
30. As a reviewer of this repo, I want evaluation reports (confusion matrix, per-class sensitivity/specificity, AUC) produced for the classifier, so that I can assess model quality the way CLAUDE.md's evaluation module already promises.

## Implementation Decisions

- **Dataset Adapter**: a BUSI adapter implements the project's common adapter interface — given a raw BUSI directory, it returns image/mask/label triples plus a split assignment per item. All BUSI-specific parsing (folder-per-class layout, `<class> (<n>).png` / `_mask[...].png` naming) lives only here.
- **Mask merging**: when an image has multiple mask files, union them into a single binary mask before any resizing or splitting.
- **Duplicate-aware split (ADR-0001)**: detect Duplicate Clusters via perceptual-hash/pixel-similarity across the full dataset; assign whole clusters (never individual images within a cluster) to train/val/test; split is 70/15/15, stratified by class label, applied at the cluster level.
- **`normal`-class masks**: when no mask file exists, synthesize an all-zero mask of the same spatial size as the image, purely so batches have uniform tensor shapes.
- **Image/mask alignment**: identical geometric transforms applied to image and mask together; bilinear interpolation for the image, nearest-neighbor for the mask.
- **Image size**: 224×224, shared with the existing global mammography config, so resizing logic doesn't need to branch per dataset.
- **Classifier**: ResNet18, ImageNet-pretrained, grayscale input replicated to 3 channels, 3-class output (benign/malignant/normal), weighted cross-entropy loss using inverse class frequency.
- **Grad-CAM**: computed against the classifier's final convolutional block for visual interpretability of predictions.
- **Checkpoint selection**: primary metric is malignant-class recall/sensitivity; macro-F1 logged alongside for context.
- **Segmentation**: MONAI U-Net, trained only on benign/malignant images with real (merged) lesion masks; `normal` images are excluded from the segmentation loss even though their synthesized all-zero mask keeps dataloader shapes uniform.
- **Radiomics extraction**: PyRadiomics restricted to shape, first-order, and GLCM feature classes via a dedicated parameters file; runs only on benign/malignant images with a real lesion mask, per ADR-0002.
- **Fusion classifier (ADR-0002)**: late fusion — concatenate the classifier's penultimate-layer embedding with the radiomics feature vector, feed into a small MLP/logistic-regression head. Benign/malignant-only label space. Two-stage training: (1) classifier trained independently, (2) frozen embeddings + precomputed radiomics features used to train the fusion head.
- **Module boundaries**: model architecture definitions (classifier, U-Net, fusion head) live together in one area so they're swappable per the existing config-driven pattern; generic train-loop/optimizer/scheduler logic lives together and is reused across all three trainable models; segmentation-specific logic that doesn't generalize (e.g. Dice loss, mask post-processing) stays scoped to the segmentation area; radiomics extraction has no existing equivalent and is its own area; the fusion classifier's two-stage training orchestration is scoped to its own area.
- **Config**: a BUSI-specific config file added alongside the existing global config file (not replacing it, not introducing a second top-level config directory) covering dataset path, image size, split ratios/seed, backbone choice, loss weighting, and radiomics feature scope.
- **Dataset acquisition**: environment-detecting logic — use the natively attached dataset path when running on Kaggle, fall back to a `kagglehub`-based download when not (e.g. Colab).
- **Delivery order**: one end-to-end notebook first, validated against the real downloaded dataset; only after it runs clean does its logic get extracted into the project's modular `src/` packages and CLI scripts following the existing `scripts/*.py` entry-point pattern.
- **Domain vocabulary**: use **Dataset Adapter**, **Duplicate Cluster**, and **Duplicate-Aware Split** as defined in `GLOSSARY.md` throughout; do not reintroduce "patient-level split" or "case-level split" language, which `GLOSSARY.md` explicitly retires for this dataset.

## Testing Decisions

- Good tests here assert on the Dataset Adapter's external contract (what image/mask/label/split-assignment it returns for a given input) rather than on internal implementation details like how hashing or merging is done internally.
- **Primary seam**: the Dataset Adapter's public interface, tested against a small synthetic fixture directory shaped like BUSI — a handful of images per class, one image with multiple mask files, one deliberately duplicated pair. Assertions cover: masks correctly unioned, the duplicate pair assigned to the same split, split stratified by class, `normal` images receiving a synthesized all-zero mask. Fully deterministic, no GPU, no real dataset download required.
- **Secondary seam**: one shape/interface smoke test per model-bearing module (classifier+Grad-CAM, U-Net, radiomics extractor, fusion head) — given tiny synthetic tensors, assert correct output shapes and that a single forward/training step runs without error. These do not re-test ResNet18/MONAI UNet/PyRadiomics internals, which are already tested upstream; they only confirm this project's glue code calls them correctly.
- **Prior art**: follows the existing `tests/` + `pytest tests/` convention already documented in CLAUDE.md.

## Out of Scope

- Phase 2 (CBIS-DDSM mammography) and Phase 3 (volumetric MRI) adapters and any dataset-specific logic for them.
- Hyperparameter tuning or chasing a specific accuracy/AUC target — this spec is about a correct, leak-free, reproducible pipeline, not peak performance.
- Deployment, serving, or any user-facing application around the model.
- Grad-CAM or equivalent interpretability tooling for the U-Net or fusion branches (Grad-CAM is in scope for the plain classifier only).
- Widening the PyRadiomics feature set beyond shape/first-order/GLCM (left as a documented future option via the params file, not implemented now).
- Any change to the existing global config file's defaults (mammography phase settings are untouched).

## Further Notes

- `docs/adr/0001-duplicate-aware-split-for-busi.md` and `docs/adr/0002-fusion-classifier-excludes-normal-class.md` record the two hard-to-reverse decisions this spec depends on; implementers should read both before starting.
- `GLOSSARY.md` at the repo root defines **Dataset Adapter**, **Duplicate Cluster**, and **Duplicate-Aware Split** — use this vocabulary in code comments, commit messages, and any further tickets split out from this spec.
- The dataset has not been downloaded yet as of this spec's writing; the Kaggle-native-path-or-`kagglehub`-fallback logic (user story 2–4) is not optional polish — without it, the notebook cannot run at all on first use.
- Counts for reference: BUSI totals 780 images — 437 benign, 210 malignant, 133 normal — per the standard published distribution.
