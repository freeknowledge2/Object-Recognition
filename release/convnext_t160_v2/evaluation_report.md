# v2 evaluation report

One-shot run of `evaluation/final_test_v2.py` on 2026-12-15 (20:42–21:00 UTC, Kaggle 2× T4), code commit `ee50518`.
All three models were scored by the same code on the same images. Source: `reports/final_test_v2_convnext_t160_oi_v2_s42.json`.

| Metric | Original v0 | Release v1 | **v2** |
|---|---|---|---|
| STL-10 official test, accuracy [95% CI] (8000) | 91.96% [91.37–92.56] | 98.88% [98.62–99.09] | 98.95% [98.74–99.17] |
| STL-10 test, macro-F1 | 0.9196 | 0.9888 | 0.9895 |
| Open Images test crops, balanced accuracy [95% CI] (4529) | 78.94% [77.82–80.04] | 91.58% [90.96–92.18] | 98.22% [97.82–98.55] |
| STL-10 test, mean over 25 corruptions | 68.12% | 94.41% | 94.73% |
| CIFAR-10, 9 mapped classes (9000) | 33.17% | 91.21% | 95.69% |
| Caltech-101 in-class images (1528) | 82.26% | 96.60% | 99.02% |
| Imagewoof dog breeds → dog (3929) | 63.93% | 95.72% | 97.38% |
| STL-10 test ECE (each model's own temperature) | 0.0635 | 0.0050 | 0.0041 |
| STL-10 test NLL | 0.3692 | 0.0425 | 0.0417 |
| OOD Caltech OOD_TEST AUROC, MSP | 0.6946 | 0.9951 | 0.9828 |
| OOD Caltech OOD_TEST AUROC, Mahalanobis | n/a | 0.9991 | 0.9994 |
Robustness by corruption group (STL-10 test):

| Corruption group | v0 | v1 | v2 |
|---|---|---|---|
| blur | 49.28% | 95.27% | 95.46% |
| noise | 69.75% | 93.46% | 94.76% |
| occlusion | 54.46% | 92.10% | 91.61% |
| lowres | 45.28% | 93.46% | 94.55% |
| light | 87.34% | 98.37% | 98.54% |
| geometry | 55.06% | 90.63% | 90.47% |
The Open Images test comes from the same collection as v2's extra training data, so it favours v2; the CIFAR-10, Caltech-101 and Imagewoof sets were not used for training, but Imagewoof is a subset of ImageNet, on which the backbones were pretrained.
