# 02: Classifier — ResNet18 3-class with Grad-CAM and evaluation report

**What to build:** In the Phase 1 notebook, a 3-class (benign/malignant/normal) ResNet18 classifier trained on the Dataset Adapter's splits (Ticket 01). The classifier is ImageNet-pretrained with its grayscale ultrasound input replicated to 3 channels, trained with inverse-class-frequency weighted cross-entropy to counter the 437/210/133 class imbalance. Checkpoint selection prioritizes malignant-class recall/sensitivity, with macro-F1 logged alongside for context. Grad-CAM visualizations are generated against the final convolutional block so predictions are inspectable. An evaluation report — confusion matrix, per-class sensitivity/specificity, and AUC — is produced on the held-out test split.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] ResNet18 loads ImageNet-pretrained weights with no architecture surgery required, consuming grayscale images replicated to 3 channels
- [ ] Training uses weighted cross-entropy with inverse class frequency, confirmed not to simply duplicate minority-class images
- [ ] The 3-class label space (benign/malignant/normal) matches the Adapter's full output, including `normal` images with their synthesized mask (mask unused by this ticket, consumed later by segmentation)
- [ ] Checkpoint selection picks the checkpoint with the best malignant-class recall; macro-F1 is computed and logged alongside every evaluated checkpoint, not just the selected one
- [ ] Grad-CAM visualizations are generated against the final conv block for a representative sample of predictions (at least one per class)
- [ ] An evaluation report on the test split includes a confusion matrix, per-class sensitivity/specificity, and AUC
- [ ] A fixed seed governs model initialization and training
- [ ] A shape/interface smoke test feeds tiny synthetic tensors through the classifier + Grad-CAM glue code and asserts correct output shapes and that one forward/training step runs without error, without re-testing ResNet18 internals
