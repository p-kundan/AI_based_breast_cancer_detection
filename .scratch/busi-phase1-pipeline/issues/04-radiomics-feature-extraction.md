# 04: Radiomics feature extraction — PyRadiomics on lesion ROIs

**What to build:** In the Phase 1 notebook, PyRadiomics feature extraction over the Dataset Adapter's merged lesion masks (Ticket 01), restricted to the shape, first-order, and GLCM feature classes — chosen for robustness to ultrasound speckle noise rather than CT/MRI-tuned feature sets. The restricted feature set is configured via a dedicated PyRadiomics parameters file (not hardcoded), so it can be widened later without touching extraction code. Extraction runs only on benign/malignant images, per ADR-0002 — `normal` images have no lesion ROI and are skipped entirely, not given a surrogate.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] PyRadiomics extraction uses only shape, first-order, and GLCM feature classes
- [ ] The restricted feature set is defined in a dedicated parameters file, not inline in extraction code
- [ ] Extraction runs only on benign/malignant images with a real (merged) lesion mask as ROI; `normal` images are skipped, with no whole-image surrogate ROI substituted
- [ ] A shape/interface smoke test runs the extractor against a tiny synthetic image+mask pair and asserts the returned feature vector has the expected shape, without re-testing PyRadiomics internals
