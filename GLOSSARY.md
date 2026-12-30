# Breast Cancer Detection

Deep learning pipeline for classifying, segmenting, and extracting quantitative imaging features from breast cancer images, across imaging modalities (ultrasound, mammography, MRI).

## Language

**Dataset Adapter**:
The module that maps one source dataset's raw files (e.g. BUSI's folder-and-filename convention) onto a single common interface of image/mask pairs and splits, so core model and training code never changes when swapping datasets.
_Avoid_: Loader, data source

**Duplicate Cluster**:
A set of two or more image files in a dataset that are exact or near-pixel-identical copies of each other, detected by perceptual hash or pixel similarity rather than by any published identifier. In **BUSI**, roughly 19% of images belong to a duplicate cluster with another image (per the 2023 *Data in Brief* erratum), and clusters can carry inconsistent annotations between their members.
_Avoid_: Patient group, case group (BUSI publishes no per-image patient ID, so grouping cannot be done by patient identity — only by detected pixel duplication)

**Duplicate-Aware Split**:
A train/val/test split performed on **Duplicate Clusters** rather than on raw images: every image in a cluster is assigned to the same split, so no duplicate leaks across split boundaries. Replaces "patient-level split" as the leakage-prevention strategy for datasets like BUSI that have no patient identifier.
_Avoid_: Patient-level split, case-level split

**Patient-Level Split**:
A train/val/test split performed by assigning every image belonging to the same patient to a single split, using the dataset's own published patient identifier. Used for **CBIS-DDSM**, which (unlike BUSI) publishes a real per-case patient ID, so grouping by identity — not by detected pixel duplication — is possible. CBIS-DDSM's official mass/calc description CSVs already separate cases into train/test by patient; validation is carved out of the official training patients by a further stratified Patient-Level Split.
_Avoid_: Duplicate-Aware Split (reserved for datasets with no patient identifier, like BUSI)
