# Corneal Endothelium Tissue Segmentation

A reproducible benchmark for segmenting corneal endothelial cells in specular
microscopy images, comparing classical image-processing methods, deep
convolutional networks and hybrid architectures under a single, unified
evaluation protocol.

## Highlights
- **Unified benchmarking** of classical, CNN and hybrid segmentation models
  using identical preprocessing, splits and metrics.
- **Morphometric evaluation** beyond overlap scores: endothelial cell density
  (ECD), coefficient of variation of cell area (CV) and hexagonality (HEX),
  compared against ground-truth annotations.
- **Cell-level explainability** to show where and why models succeed or fail.
- **Best model:** M04_ResUNet (3-seed ensemble).

## Pipeline
1. Preprocessing: Gaussian flat-field correction, CLAHE, bilateral filtering,
   padding to 512x512.
2. Training and evaluation of all models (multiple seeds).
3. Segmentation metrics: Dice, IoU, precision, recall, boundary F1.
4. Morphometric agreement: MAE, correlation, ICC, Bland-Altman analysis.
5. Explainability and error analysis.
6. Frozen external validation.

## Repository structure
- `src/` model definitions, training and evaluation code
- `models/` trained weights (if shared)
- `tests/` analysis and external-validation notebooks
- `outputs/` metric tables and figures

## Results
<!-- Add final table after the paper's numbers are confirmed -->

## Citation
<!-- Add after acceptance -->

## License
<!-- Choose a licence, e.g. MIT for code -->
