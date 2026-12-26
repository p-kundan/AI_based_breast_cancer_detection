# Fusion classifier excludes the `normal` class

The plain classifier is 3-class (benign/malignant/normal, ResNet18 + Grad-CAM), but PyRadiomics needs a lesion ROI mask to extract shape/texture features, and `normal` images have no lesion to provide one. `src/radiomics_engine/` and `src/fusion_classifier/` therefore operate on benign/malignant only; `normal` participates solely in the plain CNN classifier branch.

## Considered Options

- Use the whole image as a surrogate ROI for `normal` so the fusion branch stays 3-class: rejected, whole-image texture features have a different semantic than lesion-ROI features for the other two classes and would confuse the fusion head's learned representation.
