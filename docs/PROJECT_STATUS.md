# Project status

Last updated: 2026-12-15.

## Done

- **Original model (v0)** — ResNet-50 `SmartModel` at 96 px, `best_model_STL10.pt` (Git LFS). STL-10 test accuracy
  re-measured at 91.96%. An independent audit ([`reports/MODEL_AUDIT_REPORT.md`](../reports/MODEL_AUDIT_REPORT.md)) found
  that it generalises poorly outside STL-10 (CIFAR-10 33.2%), has no "unknown" output and was selected on the test set.
- **Reproducible pipeline** — frozen train/validation split, sealed test set, config-driven training (CPU, 1 GPU, DDP),
  validation reports with calibration, robustness and OOD metrics, pytest suite.
- **Experiments A–G** — 30+ runs on Kaggle 2× T4, all decided on validation data ([`EXPERIMENTS.md`](../EXPERIMENTS.md)).
- **Rebuilt model (v1)** — ConvNeXt-Tiny @160 with synthetic degradations, MixUp and RandomErasing; frozen before
  test access; one-shot official test: 98.88% vs 91.96% for v0 on the same images.
- **Release package** — [`release/convnext_t160_v1/`](../release/convnext_t160_v1/) with model card, evaluation report,
  preprocessing, calibration and OOD statistics, and a link to the weights on Hugging Face.
- **Release audit** — [`reports/FINAL_RELEASE_AUDIT.md`](../reports/FINAL_RELEASE_AUDIT.md).

## Open decisions (maintainer)

| Item | Status |
|---|---|
| Distribution channel for the v1 weights | decided 2026-12-15: Hugging Face ([`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)) |
| Licence of the fine-tuned weights | decided 2026-12-15: CC BY-NC 4.0 (conservative; no legal opinion obtained) |
| Merging `experiment/model-rebuild` into `main` | done (pull request #1) |
| Continuous integration (running `pytest` on pull requests) | not set up |

## Known limitations

See [README → Limitations](../README.md#limitations) and the
[model card](../release/convnext_t160_v1/model_card.md).
