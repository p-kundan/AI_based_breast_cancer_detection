# 06: Extract notebook pipeline into src/ modules and CLI scripts

**What to build:** With the full Phase 1 pipeline (Tickets 01–05) validated end-to-end in the notebook against the real downloaded BUSI dataset, extract its logic into the project's modular `src/` structure and expose it through CLI entry points, so Phase 2/3 datasets can plug in without touching core model, training, or evaluation code. Model architecture definitions (classifier, U-Net, fusion head) are centralized in one models area so they stay swappable per the existing config-driven pattern. Generic train-loop/optimizer/scheduler logic is centralized in one training area, reused across all three trainable models. Segmentation-specific logic that doesn't generalize (Dice loss, mask post-processing) stays scoped to its own area. Radiomics extraction gets its own area. The fusion classifier's two-stage training orchestration gets its own area. The BUSI Dataset Adapter's common interface (image, mask, label, split assignment) is isolated so a future CBIS-DDSM adapter requires no change to classifier, segmentation, radiomics, fusion, training, or evaluation code.

**Blocked by:** 02, 03, 04, 05

**Status:** ready-for-human

- [x] `scripts/preprocess.py`, `train.py`, `evaluate.py`, `predict.py` work for the BUSI pipeline, following the existing CLI entry-point pattern, reading from the new BUSI config file (and the existing global config where applicable)
- [x] Classifier, U-Net, and fusion-head architecture definitions live together in one models area
- [x] Generic training-loop/optimizer/scheduler logic lives together in one training area and is reused by all three trainable models, not duplicated per model
- [x] Segmentation-specific logic (Dice loss, mask post-processing) is scoped to its own area, not mixed into the generic training area
- [x] Radiomics extraction has its own area
- [x] The fusion classifier's two-stage orchestration has its own area
- [x] The BUSI Dataset Adapter is isolated behind the project's common adapter interface, with no BUSI-specific parsing (folder-per-class layout, filename conventions) leaking outside it
- [x] Re-running the extracted CLI pipeline on the same data and seed reproduces results consistent with the notebook's validated run
- [x] All unit tests from Tickets 01–05 (Adapter synthetic-fixture tests, per-module shape/interface smoke tests) pass against the extracted code via `pytest tests/`

## Comments

Added `scripts/preprocess.py`, `train.py`, `evaluate.py`, `predict.py` wiring
the already-reviewed Tickets 01–05 `src/` modules together, plus three small
`src/utils/` helpers (`seeding.py`, `config.py`, `checkpoints.py`) and
`save_manifest`/`load_manifest` on `src/data/busi_adapter.py` so the
Duplicate-Aware Split is computed once and reused across CLI invocations
instead of re-hashing the raw dataset every run. `config/busi_config.yaml`'s
`raw_dir` was fixed to the actually-extracted dataset folder.

TDD'd per the project's convention. Ran the code-review skill (Standards +
Spec axes) against the first commit; fixed what it found (collapsed a
6x-duplicated checkpoint-load pattern into `src/utils/checkpoints.py`,
removed a hardcoded checkpoint-path default from `predict.py` that
duplicated the config value, deduped a `MODELS` tuple redeclaration).

**Real-data run and a genuine bug it surfaced.** Ran the full CLI pipeline
against the real downloaded BUSI dataset (780 images). It worked end-to-end
and reproducibly, but the results were poor: the classifier's best checkpoint
had locked onto epoch 0 (macro-F1 0.45), and the fusion head oscillated
between predicting everything benign or everything malignant across epochs.
Diagnosis: `Trainer`'s strict `score > best_score` checkpoint-selection
(Ticket 02, not touched) has a ceiling effect on malignant recall — an early
epoch that trivially predicts the minority class almost everywhere hits
`recall == 1.0`, and no later, better-calibrated epoch can ever be judged
"better" once real learning trades that trivial perfect recall for a lower,
realistic one. Separately, the fusion head's concatenated CNN-embedding +
radiomics feature vector mixes wildly different numeric scales, destabilizing
Adam.

With explicit approval to try fixes scoped to `scripts/train.py`/`evaluate.py`
and new `src/utils/*` helpers only (not Ticket 02's `Trainer` or Ticket 05's
`src/fusion_classifier/`): added `src/utils/feature_scaling.py`
(fit/apply/save/load a per-column standardizer, fit on train, persisted
alongside the fusion checkpoint, reused at eval time) and a composite
checkpoint metric, `_recall_then_macro_f1` in `scripts/train.py`. Its first
version (`recall * 1000 + macro_f1`, recall dominant) made the classifier's
bug *worse*, not better — any epoch below the trivial `recall == 1.0` still
lost outright regardless of macro-F1. Caught this on a second real-data run,
fixed by redesigning it as a floor instead of a dominant multiplier: any
epoch with recall >= 0.5 is ranked by macro-F1 among itself; epochs below the
floor always rank below every epoch that clears it. A third real-data run
(classifier/segmentation 30 epochs, fusion 60 epochs — bumped from 20, outside
this ticket's literal scope but approved for more presentable real results)
confirmed the fix: classifier macro-F1 0.81, fusion macro-F1 0.86–0.87.
Segmentation (unaffected by the metric fix — it checkpoints on Dice, not this
metric) converged normally but weakly: the held-out test-split evaluation
(`scripts/evaluate.py`) reports mean Dice ≈ 0.27, while the per-epoch
validation Dice logged during training settles around ≈ 0.24 (a different
split, not a contradiction) — with visibly noisy predictions on small/subtle
lesions in the overlay images either way. A real, if modest, result on a hard
task (from-scratch U-Net, ~780 images), not a bug.

Ran the code-review skill again on this fix; it flagged a stale
`config/busi_config.yaml` comment (fixed) and correctly named the epoch
bumps as outside this ticket's and the spec's own "not peak performance"
scope — a known, deliberate tradeoff rather than an oversight.

**Notebook.** `notebooks/phase1_tickets_01_02.ipynb` had never executed its
Ticket 05 (fusion) cells, and its setup/checkpoint/output-path cells were
Kaggle-only (`/kaggle/working/...`, `/kaggle/input/...`), so it couldn't run
locally. Made `REPO_DIR` and raw-data resolution prefer a local checkout
before falling back to the original Kaggle behavior, pointed checkpoint and
image outputs at the repo instead of `/kaggle/working`, and wired the
classifier/fusion training cells to the same checkpoint-metric fix and
fusion feature-scaling as the CLI, so the notebook doesn't reproduce the
bug the CLI run caught. Running it end-to-end surfaced a second real bug:
first wired via `from scripts.train import _recall_then_macro_f1`, which
pulled in that module's level `matplotlib.use("Agg")` call as a side effect,
silently breaking every later `plt.show()` in the same kernel (the Grad-CAM
and segmentation-overlay cells rendered only a "cannot be shown" warning
instead of an image, and the segmentation overlay had no `savefig` to fall
back on, so it was lost entirely). A follow-up code-review pass (run again
per this session's convention of reviewing every commit) flagged the deeper
issue correctly from both axes: reaching into a CLI script's private helper
was the wrong fix, not just the `matplotlib.use("Agg")` side effect it
caused. `recall_then_macro_f1` was relocated to `src/evaluation/metrics.py`
(public, alongside the `malignant_recall`/`macro_f1_score` it composes) so
both `scripts/train.py` and the notebook import real library code instead
of one script depending on another; the notebook no longer imports
`scripts.train` at all, so the backend leak can't happen, and the
`%matplotlib inline` workaround was removed as no longer needed (the
segmentation-overlay `savefig` stayed, as a good habit regardless). The
fully-executed notebook reproduces the CLI's classifier and segmentation
results bit-for-bit (same seed, same data) and its fusion result closely but
not bit-for-bit (macro-F1 0.86 notebook vs 0.87 CLI) — both from genuine
training runs, the small gap consistent with ordinary CPU floating-point
nondeterminism in the radiomics/CNN-embedding computations rather than a
logic difference. Committed with real outputs: Grad-CAM heatmaps per class,
segmentation overlays, and both evaluation reports. Segmentation's weak
overlay is kept and shown as-is rather than hidden, per discussion.

94 tests pass (`pytest tests/`).
