# Evaluation report — convnext_t160_degr_mixup_re_s42_v1

All numbers are measured; nothing is extrapolated. Model selection used only the 500-image validation split,
Caltech OOD_VAL and synthetic OOD images (see `EXPERIMENTS.md`). The recipe, checkpoint, temperature and abstention threshold
were frozen in `reports/frozen/convnext_t160_degr_mixup_re_s42_v1.json` (commit b1c459b) **before** the official test was opened.

## Test access
| Time (UTC) | Event |
|---|---|
| 2026-12-15 02:38 | Kaggle run v1 failed in a copy step **before** `final_test.py` started (missing `checkpoints/` dir). No test data was read. |
| 2026-12-15 02:45 → 02:55 | `final_test.py` v2: started → completed (one-shot). Checkpoint SHA256 eac2baa6… verified against the manifest. |

Log: `reports/test_access_log.jsonl`; raw report: `reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json`.

## Official STL-10 test (8000 images), same images for both models
| Metric | New model | Original model |
|---|---|---|
| Accuracy [95% bootstrap CI] | **98.88%** [98.63–99.09] | 91.96% [91.37–92.56] |
| Macro-F1 | 0.989 | 0.920 |
| NLL | 0.043 | 0.369 |
| ECE (new: temperature-scaled, T fitted on val) | 0.005 | 0.064 |
| Brier | 0.019 | 0.135 |
| Worst class recall | cat 97.4% | dog 84.1% |
| Mean accuracy over corrupted copies | **94.4%** | 68.1% |
| — blur / noise / occlusion | 95.3 / 93.5 / 92.1% | 49.3 / 69.8 / 54.5% |
| — low resolution / geometry / lighting | 93.5 / 90.6 / 98.4% | 45.3 / 55.1 / 87.3% |

Validation accuracy at freeze time was 99.4%; the test result (98.9%) is within the expected gap for a 500-image val set.

## Generalisation (external sets, mapped classes)
| Set | New model | Original model |
|---|---|---|
| CIFAR-10, 9 mapped classes (9000 images, 32 px upscaled) | **91.2%** [90.6–91.8] | 33.2% [32.2–34.1] |
| Caltech-101 in-class images (1528) | **96.6%** [95.7–97.4] | 82.3% [80.3–84.2] |
| Imagewoof dog breeds → "dog" (3929) | **95.7%** [95.0–96.4] | 63.9% [62.5–65.4] |

## Out-of-distribution detection (AUROC / FPR at 95% TPR)
| OOD set | New: MSP | New: energy | New: Mahalanobis | Original: MSP | Original: energy |
|---|---|---|---|---|---|
| Caltech-101 OOD_TEST (categories never used for selection) | 0.995 / 1.7% | 0.998 / 1.1% | **0.999 / 0.0%** | 0.695 / 64.6% | 0.688 / 61.6% |
| Synthetic (noise, textures, blank) | 0.999 / 0.0% | 1.000 / 0.0% | 0.970 / 0.3% | 0.804 / 75.3% | 0.821 / 74.3% |

## Abstention with the frozen threshold (Mahalanobis, 95% val coverage)
- STL-10 test: 95.4% of images answered, accuracy on answered images **99.55%**.
- Caltech OOD_TEST accepted: 0.0%; synthetic OOD accepted: 0.67%.

## Cost (from validation runs, 2× T4 / CPU)
- 27.8 M parameters; batch-1 latency 6.9 ms, batch-64 52.1 ms on one T4 (measured in the validation run of this checkpoint, fp16).
- Training: ~7 min per run on 2× T4 (early stop on val, 15–26 epochs); peak 2.5 GB per GPU.

## Limitations and caveats
- STL-10 images come from ImageNet, and the backbone is ImageNet-pretrained. Absolute accuracy may be optimistic; the
  QC report found 22 test images that are near-duplicates of labelled images. Comparisons on identical images remain valid.
- The validation split (500 images) is saturated; recipe choices were decided on robustness, calibration and OOD over 3 seeds.
- Abstention rejects ~5% of in-distribution images by design (threshold rule chosen on val); a different operating point
  needs a new threshold chosen on validation data, not on the test set.
- Remaining weak spots: vertical flips (82%), 50% occlusion (88%), JPEG quality 10 (89%).
- Semi-supervised FixMatch on the 100k unlabelled images was rejected: it hurt softmax OOD detection (Experiment E).
