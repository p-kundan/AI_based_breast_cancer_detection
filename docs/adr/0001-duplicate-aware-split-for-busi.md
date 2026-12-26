# Duplicate-aware split instead of patient-level split for BUSI

BUSI publishes no per-image patient ID — only the aggregate fact that its 780 images came from 600 patients — so a classic patient-ID group-split cannot be implemented. A 2023 *Data in Brief* erratum documents the real, specific risk instead: roughly 19% of BUSI images are exact/near-duplicate copies of other images, with inconsistent annotations between duplicates, and these leak across train/val/test when split naively at image level. We detect **Duplicate Clusters** by perceptual-hash/pixel similarity across the full dataset, then perform the stratified 70/15/15 split on clusters (every image in a cluster goes to the same split) — a **Duplicate-Aware Split** — rather than grouping by patient identity, which the data doesn't support.

## Considered Options

- Patient-level/case-level split: rejected, no patient ID is published in the distributed files.
- Plain random split at image level: rejected, lets duplicate clusters leak across splits (documented in the erratum and later papers).
