# 01: BUSI Dataset Adapter & Duplicate-Aware Split

**What to build:** In the Phase 1 notebook, a BUSI Dataset Adapter that, given no local dataset, resolves the raw BUSI directory automatically (the natively attached Kaggle input path when running on Kaggle, a `kagglehub` download when not, e.g. Colab) and then returns image/mask/label/split tuples for every item: multi-mask images have their masks unioned into one binary mask; `normal`-class images (no mask file) get a synthesized all-zero mask of matching spatial size; near-duplicate images across the whole dataset are detected via perceptual-hash/pixel similarity and grouped into Duplicate Clusters; the 70/15/15 train/val/test split is stratified by class label and performed at the cluster level (every image in a cluster lands in the same split), per ADR-0001. A new BUSI-specific config file, alongside (not replacing) the existing global config, holds the dataset path, image size, split ratios, seed, and placeholder sections for backbone choice, loss weighting, and radiomics feature scope that later tickets will fill in. A fixed random seed governs the split everywhere randomness occurs.

**Blocked by:** None (can start immediately)

**Status:** ready-for-human

- [x] Environment detection correctly selects the Kaggle-native path on Kaggle and falls back to a `kagglehub` download elsewhere, with no manual API key step required on Kaggle
- [x] Images with multiple mask files are merged (unioned) into a single binary mask before any resizing or splitting
- [x] `normal`-class images receive a synthesized all-zero mask matching the image's spatial size, with no special-cased crash in the dataloader
- [x] Duplicate Clusters are detected across the full dataset and every image in a cluster is assigned to the same split (train/val/test)
- [x] The split is 70/15/15, stratified by class label, applied at the cluster level, and reproducible under a fixed seed
- [x] Identical geometric transforms apply to an image and its mask together (bilinear for the image, nearest-neighbor for the mask)
- [x] A new `config/busi_config.yaml` (or equivalent BUSI-specific file) holds dataset path, image size, split ratios/seed, and placeholder keys for backbone/loss-weighting/radiomics scope, without altering the existing global `config/config.yaml`
- [x] Deterministic unit tests exercise the Adapter's public interface (image/mask/label/split per input) against a small synthetic fixture directory shaped like BUSI, with: one image carrying multiple mask files, one deliberately duplicated pair, and samples from all three classes — no GPU and no real dataset download required
- [x] Domain vocabulary from `GLOSSARY.md` (Dataset Adapter, Duplicate Cluster, Duplicate-Aware Split) is used throughout; "patient-level split" / "case-level split" language is not reintroduced

## Comments

Implemented via TDD (`tdd` skill), 10 red→green cycles:
- `src/data/busi_adapter.py`: `load_busi_dataset`, mask merging, normal-class mask synthesis, average-hash duplicate clustering, cluster-level stratified split, `resize_image_and_mask`.
- `src/data/busi_paths.py`: `resolve_raw_data_dir` (Kaggle-native path vs. injectable `kagglehub` fallback).
- `config/busi_config.yaml`: new BUSI-specific config, global `config/config.yaml` untouched.
- Tests: `tests/data/test_busi_adapter.py`, `tests/data/test_busi_paths.py`, `tests/test_busi_config.py` (11 tests, all passing).
- Added `kagglehub` to `requirements.txt` (not exercised by tests — the downloader is injected).
- Setting status to `ready-for-human` rather than inventing a "done" status, since the project's triage vocabulary (`docs/agents/triage-labels.md`) has no closed/resolved role; a human should review and close this out.
