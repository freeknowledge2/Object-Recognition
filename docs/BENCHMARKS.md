# Benchmarks

Every number in this file is measured by code in this repository. Sources:

- v1 and v0 on the official test set and external sets: [`reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json`](../reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json)
  (summary: [`release/convnext_t160_v1/evaluation_report.md`](../release/convnext_t160_v1/evaluation_report.md))
- v0 reproduction: [`reports/baseline_original_test.json`](../reports/baseline_original_test.json)
- Model selection (validation split only): [`EXPERIMENTS.md`](../EXPERIMENTS.md) and `experiments/<run>/val_report.json`

v0 = original ResNet-50 `SmartModel` @96 px (`best_model_STL10.pt`).
v1 = rebuilt ConvNeXt-Tiny @160 px (`convnext_t160_degr_mixup_re_s42_v1`).
Confidence intervals are 95% bootstrap intervals.

## Protocol

- **Data:** the 5000 labelled STL-10 images are split once into 4500 train / 500 validation
  ([`datasets/splits/stl10_trainval_v1.json`](../datasets/splits/stl10_trainval_v1.json), group-aware so near-duplicates
  stay on one side). All model choices were made on the validation split, Caltech-101 OOD_VAL and synthetic images.
- **Test:** v1 was scored on the 8000 official test images after the recipe, checkpoint, temperature and
  abstention threshold had been frozen in [`reports/frozen/`](../reports/frozen/). It was scored again, unchanged, in the joint
  v0/v1/v2 run on the same day ([`reports/test_access_log.jsonl`](../reports/test_access_log.jsonl)); the confusion matrices are identical.
- **v0 caveat:** the original checkpoint was selected on the test set by its author (no validation split existed), so
  its test number is optimistic by construction.

## STL-10 test set (8000 images)

| Metric | v1 | v0 |
|---|---|---|
| Accuracy | **98.88%** [98.63–99.09] | 91.96% [91.37–92.56] |
| Macro-F1 | 0.989 | 0.920 |
| Top-3 accuracy | 99.96% | 97.94% |
| NLL | 0.043 | 0.369 |
| ECE | 0.005 ¹ | 0.064 |
| Brier score | 0.019 | 0.135 |

¹ v1 probabilities are temperature-scaled (T = 0.567, fitted on validation before the test); v0 has no temperature
scaling. The calibration comparison is therefore asymmetric.

### Per class

| Class | v1 precision | v1 recall | v0 precision | v0 recall |
|---|---|---|---|---|
| airplane | 0.994 | 0.994 | 0.949 | 0.950 |
| bird | 1.000 | 0.986 | 0.913 | 0.939 |
| car | 0.995 | 0.980 | 0.948 | 0.953 |
| cat | 0.984 | 0.974 | 0.898 | 0.851 |
| deer | 0.994 | 0.985 | 0.961 | 0.900 |
| dog | 0.969 | 0.989 | 0.882 | 0.841 |
| horse | 0.993 | 0.993 | 0.918 | 0.927 |
| monkey | 0.990 | 0.999 | 0.836 | 0.948 |
| ship | 0.995 | 0.996 | 0.957 | 0.956 |
| truck | 0.975 | 0.993 | 0.945 | 0.931 |

## Robustness (corrupted copies of the test set)

| Corruption family | v1 | v0 |
|---|---|---|
| Blur | 95.3% | 49.3% |
| Noise | 93.5% | 69.8% |
| Occlusion | 92.1% | 54.5% |
| Low resolution | 93.5% | 45.3% |
| Geometry | 90.6% | 55.1% |
| Lighting | 98.4% | 87.3% |
| **Mean over all corrupted copies** | **94.4%** | 68.1% |

Remaining v1 weak spots: vertical flip 82%, 50% occlusion 88%, JPEG quality 10 89%. Per-corruption values are under
`robustness_test` in the final test report.

## Generalisation to other datasets (mapped classes only)

| Set | v1 | v0 |
|---|---|---|
| CIFAR-10, 9 classes (without `frog`), 9000 images upscaled from 32 px | **91.2%** [90.6–91.8] | 33.2% [32.2–34.1] |
| Caltech-101 images of STL-10 classes, 1528 | **96.6%** [95.7–97.4] | 82.3% [80.3–84.2] |
| Imagewoof dog breeds → "dog", 3929 | **95.7%** [95.0–96.4] | 63.9% [62.5–65.4] |

## Out-of-distribution detection (AUROC / FPR at 95% TPR)

| OOD set | v1 MSP | v1 energy | v1 Mahalanobis | v0 MSP | v0 energy |
|---|---|---|---|---|---|
| Caltech-101 OOD_TEST (categories never used for selection) | 0.995 / 1.7% | 0.998 / 1.1% | **0.999 / 0.0%** | 0.695 / 64.6% | 0.688 / 61.6% |
| Synthetic: 200 uniform-noise + 100 solid-colour images | 0.999 / 0.0% | 1.000 / 0.0% | 0.970 / 0.3% | 0.804 / 75.3% | 0.821 / 74.3% |

### Abstention at the frozen threshold (v1, Mahalanobis, 95% validation coverage)

| | Value |
|---|---|
| STL-10 test images answered | 95.4% |
| Accuracy on answered images | 99.55% |
| Caltech OOD_TEST images accepted | 0.0% |
| Synthetic OOD images accepted | 0.67% |

## Cost

| | v1 | v0 |
|---|---|---|
| Parameters | 27.8 M | 24.7 M |
| Input size | 160×160 | 96×96 |
| Latency, batch 1 | 6.9 ms (one T4, fp16) | 21.3 ms (CPU, 4 threads) ² |
| Latency, batch 64 | 52.1 ms (one T4, fp16) | — |
| Training | ~7 min per run on 2× T4, 15–26 epochs with early stopping | not reproducible (training script not in the repository) |

² Measured on different hardware than v1 (see [`reports/MODEL_AUDIT_REPORT.md`](../reports/MODEL_AUDIT_REPORT.md)); not
directly comparable.

## How v1 was chosen (validation split, 500 images)

Validation accuracy saturates near 99% for every pretrained candidate (95% CI ≈ ±1–2 pp), so ties were broken by
robustness, calibration and OOD detection over three seeds. Main steps (full table in [`EXPERIMENTS.md`](../EXPERIMENTS.md)):

| Step | Finding |
|---|---|
| A0 original recipe, val-selected | 91.2% val, consistent with v0's 92.0% test, so the split is a sane proxy |
| A/B ResNet-50 new pipeline at 96/160/224 px | 160 px best robustness (0.878); chosen resolution |
| C backbones at 160 px | ConvNeXt-Tiny best (val 99.0–99.2%, robustness 0.928–0.934 over 3 seeds); training from scratch 73.4% |
| D augmentation ablations | synthetic degradations help noise / low-resolution; MixUp helps raw calibration; others within seed noise |
| E FixMatch on 100k unlabelled images | rejected: softmax OOD detection degrades (Caltech MSP AUROC 0.898) |
| F/G combinations, 3 seeds | degradations + MixUp + RandomErasing chosen: robustness 0.941–0.947, val ECE 0.041–0.054 |
