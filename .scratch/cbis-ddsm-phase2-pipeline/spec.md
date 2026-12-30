Status: ready-for-agent

# Phase 2 — CBIS-DDSM Mammography Prototype

## Problem Statement

Phase 1 (`busi-phase1-pipeline`) built a config-driven pipeline for BUSI
(breast ultrasound) and ended with a working classifier, U-Net segmentation,
and radiomics-driven fusion classifier, all sitting behind a BUSI Dataset
Adapter. The project's central architectural claim — that swapping datasets
across phases requires zero rewriting of core model, training, or evaluation
code — is still unproven: it has only ever been exercised against one
dataset. CBIS-DDSM is a materially different source in several ways that
BUSI's adapter never had to handle: it is DICOM-derived (not native PNG), it
publishes real per-case patient IDs (BUSI doesn't), it has no `normal` class
(every case has an abnormality), its pathology label has a third value
(`BENIGN_WITHOUT_CALLBACK`) BUSI never needed to resolve, and it splits
further into two abnormality subtypes (mass, calcification) with distinct
metadata. Validating that `build_resnet18_classifier` and
`classification_dataset.py` still work unchanged against this is the actual
goal of this phase; the Kaggle-hosted CSVs also carry a known path
inconsistency (`dicom_info.csv`/description-CSV path columns point at the
original DICOM-era locations and sometimes reference the wrong file) that
has to be worked around before any of that can be tested.

## Solution

One exploratory notebook, `notebooks/phase2_CBIS_DDSM.ipynb`, written
inline (no `src/` modules, no CLI scripts, no automated tests yet — see Out
of Scope). It downloads the Kaggle-hosted JPEG-converted copy of CBIS-DDSM,
builds the image/mask/label/split interface in notebook cells, and trains
`build_resnet18_classifier` (imported unchanged from `src/models/classifier.py`)
against it, reusing `classification_dataset.py` and
`src/evaluation/metrics.py::recall_then_macro_f1` as-is. If/when this proves
out, a later ticket extracts the adapter logic into a real
`src/data/cbis_ddsm_adapter.py`, following the same path Phase 1 took
(ticket 06).

## User Stories

1. As a researcher, I want both mass and calcification cases combined into
   one dataset, so that the adapter logic is tested against CBIS-DDSM's
   actual heterogeneity rather than one cherry-picked subtype.
2. As a researcher, I want each abnormality's cropped (ROI-centered) image
   used as "the image", not the full mammogram, so that granularity matches
   BUSI's already lesion-centric scans and the existing classifier code
   applies with no changes.
3. As a researcher, I want `BENIGN_WITHOUT_CALLBACK` folded into `benign`,
   giving a clean 2-class benign/malignant task with no `normal` class, so
   that `num_classes: 2` in `config/config.yaml` (written before any BUSI
   code existed) is finally exercised correctly.
4. As a reviewer, I want CBIS-DDSM's official train/test case lists (from
   the mass/calc description CSVs, patient-disjoint) used as train and
   test, with validation carved out of the official training patients via a
   stratified **Patient-Level Split** (see `GLOSSARY.md`), so that leakage
   prevention uses the dataset's own real patient identifier instead of
   BUSI's perceptual-hash workaround.
5. As a researcher running this on Kaggle or Colab, I want the same
   environment-detecting download pattern BUSI used (`busi_paths.py`'s
   native-path-or-`kagglehub`-fallback), applied to
   `awsaf49/cbis-ddsm-breast-cancer-image-dataset`, so the notebook runs
   unmodified on either platform.
6. As a maintainer, I want image/mask/cropped-image paths resolved by
   scanning the dataset's `jpeg/` folder and joining on each row's
   identifying fields, not by trusting the description CSVs' path columns
   literally, so that the known DICOM-era path mismatch doesn't silently
   produce wrong images or masks.
7. As a researcher, I want the classifier trained via
   `build_resnet18_classifier(num_classes=2)` and
   `recall_then_macro_f1` checkpoint selection, completely unchanged from
   Phase 1's calls, so that a genuine zero-rewrite result (or a concrete
   counterexample) comes out of this experiment.
8. As a future developer, I want this phase's real decisions (abnormality
   scope, label folding, split strategy, path-resolution workaround) written
   down here and in `GLOSSARY.md`, so that whoever later extracts this into
   `src/data/cbis_ddsm_adapter.py` doesn't have to re-derive them from
   notebook cells.

## Implementation Decisions

- **Scope**: adapter-equivalent logic + classifier only. Segmentation,
  radiomics, and fusion are deferred to later tickets (CBIS-DDSM does
  provide ROI masks, so they're possible later — just not part of this
  pass).
- **Delivery form**: a single notebook, no `src/` modules, no CLI scripts.
  Modularization is deferred until the notebook runs clean against real
  data and the result looks worth productionizing — same arc as Phase 1.
- **Abnormality types**: mass and calcification combined into one dataset;
  subtype-specific metadata (mass shape/margin, calc type/distribution)
  carried through as unused extra columns for now.
- **Image granularity**: the per-abnormality **cropped** image (ROI-centered
  patch), not the full mammogram.
- **Label folding**: `BENIGN_WITHOUT_CALLBACK` → `benign`. Final label space:
  `[benign, malignant]`. No `normal` class exists in CBIS-DDSM.
- **Split**: official per-case train/test lists from the mass/calc
  description CSVs (patient-disjoint) used as published; validation carved
  out of the official training patients via a stratified **Patient-Level
  Split** (see `GLOSSARY.md`) — not a **Duplicate-Aware Split**, which is
  BUSI-specific.
- **Dataset source**: Kaggle-hosted JPEG-converted copy,
  `awsaf49/cbis-ddsm-breast-cancer-image-dataset`, via the same
  Kaggle-native-path-or-`kagglehub`-fallback pattern as `busi_paths.py`.
  Real DICOM decoding via `pydicom` against the official TCIA release is
  deferred to a future modularization ticket.
- **Path resolution workaround**: the dataset's own path columns
  (`image file path`, `cropped image file path`, `ROI mask file path`) are
  known to reference original DICOM-era locations that don't line up
  cleanly with the Kaggle copy's actual `jpeg/<SeriesInstanceUID>/<n>.jpg`
  layout, and some rows' mask-path column has been reported to point at a
  cropped image instead of an actual mask. Resolve by scanning the `jpeg/`
  folder and joining on identifying fields (patient ID, side, view,
  abnormality ID) rather than trusting the path strings; drop any row that
  doesn't resolve to a real file, logging how many were dropped.
- **Classifier**: `build_resnet18_classifier(num_classes=2)` from
  `src/models/classifier.py`, imported and used unchanged.
  `config/config.yaml`'s `model.architecture` is corrected from a stale
  `resnet50` placeholder to `resnet18` to match what the code actually
  builds.
- **Checkpoint selection**: reuse `recall_then_macro_f1` from
  `src/evaluation/metrics.py` unchanged.
- **Config**: `config/config.yaml` (already designated as the mammography
  config per `busi_config.yaml`'s own header comment) gains
  `data.dataset_id` and `data.abnormality_types`; no new config file.

## Testing Decisions

Deferred. This phase is a single exploratory notebook with no `src/`
modules to unit-test yet; automated tests follow modularization, per
Phase 1's own ticket 06 precedent.

## Out of Scope

- Segmentation, radiomics extraction, and fusion classification for
  CBIS-DDSM (possible later — CBIS-DDSM does provide ROI masks — but not
  part of this pass).
- Extracting any of this into `src/` modules or CLI scripts.
- Real DICOM decoding via `pydicom` against the official TCIA release
  (this pass uses the Kaggle JPEG-converted copy).
- Hyperparameter tuning or chasing a specific accuracy/AUC target.
- Phase 3 (volumetric MRI).

## Further Notes

- `GLOSSARY.md` defines **Patient-Level Split** alongside the existing
  **Duplicate-Aware Split** — use the former for CBIS-DDSM language, the
  latter stays BUSI-specific.
- No ADR is warranted yet: nothing here is a hard-to-reverse structural
  decision the way ADR-0001/0002 were for BUSI. If the path-resolution
  workaround or the label-folding choice turns out to need defending later
  (e.g. if it's revisited for the eventual `src/` adapter), write one then.
- Counts for reference (per the dataset's standard published distribution):
  CBIS-DDSM totals roughly 3,103 abnormalities across ~1,566 patients
  (1,696 mass, 1,872 calcification ROIs per one published review) — an
  order of magnitude more cases than BUSI's 780 images, and with real
  patient-level train/test provenance BUSI never had.
