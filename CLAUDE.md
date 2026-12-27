# AI-Based Breast Cancer Detection

Deep learning project for detecting breast cancer from medical images
(mammograms, e.g. CBIS-DDSM, MIAS, INbreast), classifying findings as
benign or malignant.

## Project layout

```
.
├── config/
│   └── config.yaml        # dataset paths, preprocessing, model, training settings
├── data/
│   ├── raw/                # original dataset files (DICOM/PNG), never edited
│   ├── processed/          # cleaned/resized/normalized images ready for training
│   └── external/           # third-party data (e.g. pretrained weights, reference data)
├── notebooks/               # exploratory analysis, prototyping
├── src/
│   ├── data/                # dataset loading, train/val/test splitting
│   ├── preprocessing/       # DICOM conversion, resizing, normalization, CLAHE
│   ├── models/               # model architectures (CNNs, transfer learning heads)
│   ├── training/              # training loops, optimizers, schedulers
│   ├── evaluation/            # metrics (accuracy, AUC, sensitivity/specificity), reports
│   └── utils/                 # shared helpers (config loading, logging, seeding)
├── models/                    # saved model checkpoints (gitignored, kept via .gitkeep)
├── outputs/
│   ├── logs/                  # training logs
│   ├── predictions/           # inference outputs
│   └── reports/               # evaluation reports, confusion matrices, plots
├── scripts/                    # CLI entry-point scripts (train, evaluate, predict)
├── tests/                      # unit tests
├── requirements.txt

```

Raw data, processed data, and model checkpoints are gitignored (see
`.gitignore`) since medical imaging datasets are large and often
license-restricted — only `.gitkeep` placeholders are tracked.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/install_pyradiomics.sh   # radiomics features (Ticket 04); see its header for why
```

## Getting data

Download a mammography dataset (e.g. [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/),
[MIAS](https://www.repository.cam.ac.uk/items/b6a97f0c-3b95-44f0-983f-2f6198cbe928),
or [INbreast](https://www.kaggle.com/datasets/tommyngx/inbreast2012)) and place
the raw files under `data/raw/`. Update `dataset_name` and `raw_dir` in
`config/config.yaml` if needed.

## Configuration

All paths and hyperparameters (image size, batch size, learning rate, model
architecture, epochs, device, etc.) live in `config/config.yaml`. Scripts and
training code should read from this file rather than hardcoding values.

## Running the pipeline

These entry-point scripts live in `scripts/` and are added as the pipeline is
implemented:

```bash
# Preprocess raw images into data/processed/
python scripts/preprocess.py --config config/config.yaml

# Train a model
python scripts/train.py --config config/config.yaml

# Evaluate a trained checkpoint
python scripts/evaluate.py --config config/config.yaml --checkpoint models/<checkpoint>.pt

# Run inference on a new image
python scripts/predict.py --config config/config.yaml --image path/to/image.png
```

## Tests

```bash
pytest tests/
```

## Agent skills

### Issue tracker

Issues and specs live as markdown files under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`), recorded as `Status:` lines in local issue files. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Code Documentation Standards

1. Module-Level ASCII Flow Diagram:
Every .py file inside src/ must begin with a module docstring containing a clear ASCII flow diagram that shows inputs (file paths, array/tensor shapes, dtypes), transformation steps, and outputs.python
"""
[Input: BUSI PNG + Mask(s)] ──► [Resize & Merge Masks (OR)] ──► [Tensor (1, 256, 256)]
"""
2. Detailed Google-Style Docstrings:
Every function and class inside src/ must include a Google-style docstring documenting Args (including parameter types and tensor shapes), Returns (including return types and tensor shapes), and Raises (for invalid paths, shapes, or empty masks).
