# 01: CBIS-DDSM notebook prototype — adapter logic + classifier, unmodularized

**What to build:** `notebooks/phase2_CBIS_DDSM.ipynb`. Download the
Kaggle-hosted `awsaf49/cbis-ddsm-breast-cancer-image-dataset` (JPEG-converted
CBIS-DDSM) using the same Kaggle-native-path-or-`kagglehub`-fallback pattern
as `busi_paths.py`. Combine the mass and calc case-description CSVs (train +
test), resolve each row's cropped-image file by scanning the dataset's
`jpeg/` folder and joining on identifying fields rather than trusting the
CSV's own path column (known to reference stale DICOM-era locations) — drop
and log any row that doesn't resolve. ROI-mask resolution is not needed this
round (segmentation is out of scope, see spec.md); only the cropped image is
required. Fold
`BENIGN_WITHOUT_CALLBACK` into `benign`, giving a 2-class
`[benign, malignant]` label space with no `normal` class. Use the official
per-case train/test split as published (patient-disjoint); carve validation
out of the official training patients via a stratified Patient-Level Split
(see `GLOSSARY.md`). Train `build_resnet18_classifier(num_classes=2)` from
`src/models/classifier.py` (imported, not reimplemented) using
`classification_dataset.py` and `recall_then_macro_f1` from
`src/evaluation/metrics.py`, both also imported unchanged. Read
`data.dataset_id`, `data.abnormality_types`, `data.image_size`, and
`model.*`/`training.*` values from `config/config.yaml`.

**Blocked by:** none

**Status:** ready-for-human

- [ ] Notebook downloads the dataset via the Kaggle-native-or-`kagglehub`
      pattern and runs unmodified on both Kaggle and a local/Colab checkout
- [ ] Mass and calc CSVs (train + test) are combined into one table covering
      both abnormality types
- [ ] Every row's cropped-image path is resolved by scanning `jpeg/` and
      joining on identifying fields, not by trusting the CSV's path column;
      unresolvable rows are dropped with a logged count
- [ ] `BENIGN_WITHOUT_CALLBACK` is folded into `benign`; final label space is
      exactly `[benign, malignant]`
- [ ] Split uses the official per-case train/test lists as published
      (patient-disjoint); validation is a stratified Patient-Level Split
      carved out of the official training patients only
- [ ] Classifier training calls `build_resnet18_classifier` and
      `classification_dataset.py` imported from `src/`, with no reimplementation
      of either in the notebook
- [ ] Checkpoint selection uses `recall_then_macro_f1` imported from
      `src/evaluation/metrics.py`, unchanged
- [ ] Notebook reads `data.dataset_id`, `data.abnormality_types`,
      `data.image_size`, `model.*`, `training.*` from `config/config.yaml`
      rather than hardcoding them
- [ ] Runs end-to-end against the real downloaded dataset at least once, with
      real metrics and at least one qualitative check (a handful of resolved
      cropped images plotted with their benign/malignant label) committed as
      notebook output

## Comments

Wrote `notebooks/phase2_CBIS_DDSM.ipynb` end to end: repo-on-kernel cell,
`config/config.yaml` loading, `resolve_raw_data_dir` reused unchanged with
`DATASET_ID = awsaf49/cbis-ddsm-breast-cancer-image-dataset`, CSV discovery
by searching rather than hardcoding exact relative paths, mass+calc/train+test
combination with `BENIGN_WITHOUT_CALLBACK` folded into `benign`,
UID-based `jpeg/` path resolution (not trusting the CSV's own path column),
a `GroupShuffleSplit`-based Patient-Level Split carving validation out of the
official training patients, a `CbisSample` stand-in for the adapter
interface, and classifier training/evaluation calling
`build_resnet18_classifier`, `AdapterClassificationDataset`,
`build_class_weighted_cross_entropy`, `Trainer`, and `recall_then_macro_f1`
all imported unchanged from Phase 1.

Every code cell passed a syntax check; the notebook was **not** run against
the real dataset — no Kaggle API credentials are configured in this
environment, and downloading `awsaf49/cbis-ddsm-breast-cancer-image-dataset`
(several GB) wasn't started without that being an explicit, separate ask.
Also unverified: the exact CSV column names and `jpeg/` folder layout this
Kaggle copy actually uses — the parsing cells (section 4 CSV discovery,
section 6 path resolution) were written defensively (search by filename
substring, normalize column names, raise with a clear message on nothing
found) specifically because that layout couldn't be confirmed from here
(Kaggle's dataset page is JS-rendered; a plain fetch only returned the page
title). All acceptance checkboxes above stay unchecked until a real run
against the downloaded dataset confirms the resolution logic actually works
and produces real metrics.

Ran the code-review skill (Standards + Spec axes) against both commits.
Fixed what it found: `CLASSES` now reads `config["model"]["classes"]`
instead of being hardcoded (added that key to `config/config.yaml`,
mirroring `busi_config.yaml`); `data.abnormality_types` now actually drives
which CSVs get loaded instead of sitting unused; the path-resolution cell
now really joins on identifying fields (parses patient_id/side/view/
abnormality_id out of the CSV's own case-folder path component and
requires them to agree with the row's own columns) instead of only
extracting a UID substring from the path column the spec calls unreliable;
the Patient-Level Split now uses `StratifiedGroupKFold` instead of a plain
`GroupShuffleSplit`, matching the spec's "stratified" requirement; the
weighted-loss `criterion` is now moved to `device` (Phase 1's own notebook
does this; CBIS-DDSM's config targets `cuda`, so this was a likely
first-run crash); `CbisSample` is now a `@dataclass` with a docstring,
matching `BusiSample`'s style; and the over-long `GLOSSARY.md` entry was
trimmed to two sentences per `GLOSSARY-FORMAT.md`. `pytest tests/` (94
tests, untouched by this ticket) still passes.
