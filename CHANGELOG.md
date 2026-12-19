# Changelog

All notable changes to this project are documented here. Dates are UTC.

## [Unreleased] — corrections, 2026-12-19

No change to weights, thresholds, result files or predictions.

### Fixed
- Documentation said the model abstains when the score is *above* the threshold. It abstains *below* it, as the code always did.
- `MODEL_ZOO.md`: the CIFAR-10 class left out is `frog`, not `monkey`; Open Images accuracy and balanced accuracy are shown separately.
- `tools/make_model_zoo.py` always writes UTF-8 and forward slashes; on Windows its output differed from the committed file.
- v1 and v2 are no longer described as tied, nor the test set as opened once: v1 was scored twice (see `reports/test_access_log.jsonl`).
- Claims that every unknown object is rejected were replaced by the measured acceptance counts.

### Added
- `tests/test_abstain_rule.py`: score definition, both sides of the threshold, equality, generator output.

## Merged by pull request #6 (2026-12-19), branch `docs/technical-model-zoo`

### Removed
- Tkinter desktop GUI of the original model (`gui_classifier.py`, `test_gui.py`) and its `tk` dependency. The
  repository has no graphical interface; v0 inference remains available through `predict_simple.py`.

### Added
- `MODEL_ZOO.md`: released models (official test, external sets, per class, robustness, OOD) and all 31 baseline
  runs (validation split, training time and memory, inference time), generated from the committed result files by
  `tools/make_model_zoo.py`; `tests/test_model_zoo.py` checks that it is up to date.

### Changed
- README restructured as a technical project page: installation, getting started, model zoo summary, licence, citing.
- `requirements.txt` reduced to what `predict_simple.py` imports.

## Pull request #4 — merged into `main` (2026-12-18), branch `release/v2-weights`
- v2 weights added to the repository with Git LFS: `release/convnext_t160_v2/best_model.pt` (fp32 state_dict, 111 MB,
  SHA-256 `90b354d4…`) with the full v2 release package (config, preprocessing, calibration, OOD stats, model card,
  evaluation report). Licence CC BY-NC 4.0, same as v1.
- `tests/test_release_v2.py`: v2 package tests (no download beyond `git lfs pull`).
- README rewritten around v2: shorter, quick start with download and usage first, model comparison table; the
  comparison charts moved to `docs/FIGURES.md`.

## Pull request #3 — merged into `main` (2026-12-15), branch `docs/v2-in-readme`

### Added
- v2 (ConvNeXt-Tiny @160 trained on STL-10 + 83,549 Open Images V7 crops) in the README tables and all comparison
  charts. Measured results copied from branch `experiment/v2-openimages`: `reports/final_test_v2_convnext_t160_oi_v2_s42.json`,
  `reports/v2/V2_REPORT.md`, `reports/frozen/convnext_t160_oi_v2_s42.json`, `reports/v2/training_history_v2.csv`, and the
  two v2 entries of `reports/test_access_log.jsonl`. v2 weights and training code are not on `main`.

## Pull request #2 — merged into `main` (2026-12-15), branch `release/v1-weights-and-figures`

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
