# Comparison figures

Original model (v0), release model (v1) and v2. Every chart is drawn by
[`reports/figures/make_comparison_figures.py`](../reports/figures/make_comparison_figures.py) from the measured result files
listed in the [README](../README.md#models); nothing is re-measured or estimated, and the sealed test set is not read again. Each chart
exists in a light and a dark version and follows your GitHub theme. Regenerate with
`python reports/figures/make_comparison_figures.py` (needs `matplotlib`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/01_headline_accuracy-dark.png">
  <img alt="Accuracy of v0, v1 and v2 on STL-10 and four other test sets" src="../reports/figures/01_headline_accuracy.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/02_per_class-dark.png">
  <img alt="Per-class recall and precision of v0 and v1" src="../reports/figures/02_per_class.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/03_confusion_matrices-dark.png">
  <img alt="Confusion matrices of v0 and v1, errors only" src="../reports/figures/03_confusion_matrices.png" width="100%">
</picture>

The largest remaining error is car → truck for both v1 (16 images) and v2 (13 images).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/04_robustness_per_corruption-dark.png">
  <img alt="Accuracy of v0 and v1 on 25 corrupted copies of the test set" src="../reports/figures/04_robustness_per_corruption.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/05_degradation_curves-dark.png">
  <img alt="Accuracy as blur, low resolution, noise, occlusion, rotation and JPEG compression get stronger" src="../reports/figures/05_degradation_curves.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/06_calibration_confidence-dark.png">
  <img alt="Calibration metrics and confidence versus accuracy under corruption" src="../reports/figures/06_calibration_confidence.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/07_ood_detection-dark.png">
  <img alt="Out-of-distribution detection, AUROC and FPR at 95% TPR" src="../reports/figures/07_ood_detection.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../reports/figures/08_training_curves-dark.png">
  <img alt="Training curves of v0 and v1" src="../reports/figures/08_training_curves.png" width="100%">
</picture>

v1's and v2's train accuracy is measured on MixUp / erased images, so it is lower by design.
