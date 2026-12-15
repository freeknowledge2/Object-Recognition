# Changelog

All notable changes to this project are documented here. Dates are UTC.

## [Unreleased] — branch `experiment/v2-openimages` (2026-12-15)

### Added
- Dataset v2: 83,549 Open Images V7 object crops for the ten classes (`datasets/openimages.py`, `scripts/openimages/`,
  crop list `datasets/splits/openimages_v1_subset.csv.gz`), near-duplicate exclusion list (3,677 crops).
- Training: class-rebalanced sampler, weight EMA, layer-wise LR decay, stochastic depth (`training/train.py`,
  `models/factory.py`); configs `v2_oi_v1recipe.yaml`, `v2_oi_improved.yaml`; experiments N0, N1 (3 seeds).
- v2 model `convnext_t160_oi_v2_s42`: frozen manifest, one-shot three-model test `evaluation/final_test_v2.py`,
  release package without weights `release/convnext_t160_oi_v2/`, report `reports/v2/V2_REPORT.md`,
  figures `reports/figures_v2/`.

### Changed
- `kaggle/job.py` leaves PNG, NPZ and `.csv.gz` files out of the kernel bundle (Kaggle rejected a 7 MB script).

## [Unreleased] — branch `release/v1-weights-and-figures`

### Added
- v1 weights `best_model.pt` (SHA-256 `3b4af95e…`) published on Hugging Face as [`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160). Licence of the weights: CC BY-NC 4.0.
- Before/after comparison figures (`reports/figures/`, 8 PNGs) generated from measured result files by
  `reports/figures/make_comparison_figures.py`; original-model training log `reports/baseline_original_history.json`.

## Pull request #1 — merged into `main` (2026-12-15)

### Added
- Reproducible training and evaluation pipeline: `datasets/`, `models/`, `training/`, `evaluation/`, `configs/`.
- Frozen 4500/500 train/validation split of the labelled STL-10 images (`datasets/splits/stl10_trainval_v1.json`).
- Sealed official test set with a one-shot, logged final evaluation (`evaluation/final_test.py`).
- Experiments A–G with per-run configs, histories and validation reports (`experiments/`, `EXPERIMENTS.md`).
- Rebuilt model v1 (ConvNeXt-Tiny @160): release package without weights in `release/convnext_t160_v1/`, inference
  CLI/API `release/predict.py`, model card and evaluation report.
- Reports: original-model audit, data QC, frozen manifest, final test results, release audit, pre-merge audit.
- pytest suite (`tests/`), pinned release requirements, Kaggle job helper.
- `checkpoints/baseline_original.pt`, a byte-identical copy of the original weights (same Git LFS object).
- Documentation: rewritten README, training guide, API reference, benchmarks; changelog, security policy, issue and
  pull request templates.

### Changed
- README and docs now report only measured numbers. Earlier claims that could not be reproduced were removed
  (for example 87.3% on CIFAR-10; measured: 33.2% for the original model) and references to files that are not in the
  repository (`quick_predict.py`, `use_model.py`, `colab_training.py`, `training_results.png`) were dropped.

### Not included (at merge time)
- The v1 weights (`best_model.pt`): added afterwards, see above.

## [0.1.0] — original release on `main`

- ResNet-50 STL-10 classifier (`best_model_STL10.pt`, Git LFS), GUI (`gui_classifier.py`) and CLI (`predict_simple.py`).
