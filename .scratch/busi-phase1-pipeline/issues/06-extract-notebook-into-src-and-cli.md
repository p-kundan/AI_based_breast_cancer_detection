# 06: Extract notebook pipeline into src/ modules and CLI scripts

**What to build:** With the full Phase 1 pipeline (Tickets 01–05) validated end-to-end in the notebook against the real downloaded BUSI dataset, extract its logic into the project's modular `src/` structure and expose it through CLI entry points, so Phase 2/3 datasets can plug in without touching core model, training, or evaluation code. Model architecture definitions (classifier, U-Net, fusion head) are centralized in one models area so they stay swappable per the existing config-driven pattern. Generic train-loop/optimizer/scheduler logic is centralized in one training area, reused across all three trainable models. Segmentation-specific logic that doesn't generalize (Dice loss, mask post-processing) stays scoped to its own area. Radiomics extraction gets its own area. The fusion classifier's two-stage training orchestration gets its own area. The BUSI Dataset Adapter's common interface (image, mask, label, split assignment) is isolated so a future CBIS-DDSM adapter requires no change to classifier, segmentation, radiomics, fusion, training, or evaluation code.

**Blocked by:** 02, 03, 04, 05

**Status:** ready-for-agent

- [ ] `scripts/preprocess.py`, `train.py`, `evaluate.py`, `predict.py` work for the BUSI pipeline, following the existing CLI entry-point pattern, reading from the new BUSI config file (and the existing global config where applicable)
- [ ] Classifier, U-Net, and fusion-head architecture definitions live together in one models area
- [ ] Generic training-loop/optimizer/scheduler logic lives together in one training area and is reused by all three trainable models, not duplicated per model
- [ ] Segmentation-specific logic (Dice loss, mask post-processing) is scoped to its own area, not mixed into the generic training area
- [ ] Radiomics extraction has its own area
- [ ] The fusion classifier's two-stage orchestration has its own area
- [ ] The BUSI Dataset Adapter is isolated behind the project's common adapter interface, with no BUSI-specific parsing (folder-per-class layout, filename conventions) leaking outside it
- [ ] Re-running the extracted CLI pipeline on the same data and seed reproduces results consistent with the notebook's validated run
- [ ] All unit tests from Tickets 01–05 (Adapter synthetic-fixture tests, per-module shape/interface smoke tests) pass against the extracted code via `pytest tests/`
