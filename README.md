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
- **External (cross-dataset) validation** of the best model, frozen and
  evaluated zero-shot on an independent dataset.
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
- `notebooks/` analysis and external-validation notebooks
- `results/` metric tables and figures

## Data
Images come from Sankara Eye Hospital. Patient data is not distributed here;
see the data section for access details. The external validation set is
described in the paper.

## Results
<!-- Add final table after the paper's numbers are confirmed -->

## Citation
<!-- Add after acceptance -->

## License
<!-- Choose a licence, e.g. MIT for code -->
