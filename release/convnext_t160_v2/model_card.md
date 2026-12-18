# Model card: STL-10 classifier v2 (ConvNeXt-Tiny @160, STL-10 + Open Images)

**Date:** 2026-12-15. **Contact:** GitHub issues on https://github.com/freeknowledge2/Object-Recognition.

**Task:** 10-class image classification (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck) with an
"unknown" (abstain) output for images unlike any of the classes. Same task, preprocessing and output format as v1.

**Architecture:** torchvision ConvNeXt-Tiny (ImageNet-1k weights `IMAGENET1K_V1`), linear head, 27.8 M parameters, 160×160 input.

**Training data:** 4,500 STL-10 train images + 83,549 Open Images V7 object crops (192 px) after removing 3,677
near-duplicates of test images (`datasets/openimages.py`). Validation: 500 STL-10 images + 2,185 Open Images crops.

**Recipe** (`configs/v2_oi_improved.yaml`): AdamW, layer-wise LR decay 0.7 (top 2e-4, head 1e-3), weight decay 0.05,
half-epoch head warm-up, cosine schedule, 12 epochs, label smoothing 0.1, stochastic depth 0.1, weight EMA 0.9995,
square-root class-rebalanced sampling with STL-10 images ×3; augmentation as v1 (RandomResizedCrop, flip, colour jitter,
blur/down-sampling/noise/JPEG degradations, MixUp 0.2, RandomErasing 0.25). 2× T4, about 50 minutes.

**Outputs:** probabilities calibrated with T = 0.664 (fitted on STL-10 val) and an abstain flag (Mahalanobis distance
to class means of the STL-10 training features; threshold keeps 95% of val images).

**Results (official test sets, measured once):** STL-10 test 98.95% [98.74–99.17] (v1 98.88%); CIFAR-10 9 classes 95.7%
(v1 91.2%); Caltech-101 in-class 99.0% (v1 96.6%); mean over 25 corruptions 94.7% (v1 94.4%). Full table:
`evaluation_report.md`; write-up: `reports/v2/V2_REPORT.md`.

**Limitations:** softmax-confidence OOD is weaker than v1 (Caltech AUROC 0.983 vs 0.995), use the `abstain` flag;
about 4% of valid images are rejected at the frozen threshold; pretraining data (ImageNet) may overlap STL-10;
near-duplicate removal used a similarity threshold and cannot exclude heavily re-cropped copies.

**Weights:** `model_fp16.safetensors` in this directory (in git, 55.7 MB), SHA-256
`f77d568ac87839a6e3882188bca8300b3beae154f9c400b30f39574aac6f3ba9`. It is the trained fp32 state_dict
(`best_model.pt`, SHA-256 `90b354d4314746fdda6cff3055c03977e3107ee5d98aafaa756230ab0e4d4f13`) rounded to float16 so it
fits in git without Git LFS; `release/predict.py` loads it and casts it back to float32. Largest per-weight rounding
error 0.0019. Full training checkpoint SHA-256 `73b06369…` in `reports/frozen/convnext_t160_oi_v2_s42.json`.
The `configs/v2_oi_improved.yaml` and `datasets/openimages.py` files named above are on branch `experiment/v2-openimages`.

**Licences and terms:** code MIT. **v2 weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)**
(non-commercial), the same licence as v1. Open Images annotations CC BY 4.0; Open Images images are listed as CC BY 2.0
with per-image authors (attribution data in the Open Images metadata). The pretrained backbone comes from ImageNet, whose
terms allow non-commercial research only; whether weights fine-tuned from it can carry any licence has not had legal
review, so CC BY-NC 4.0 is the conservative choice, not a legal opinion.
