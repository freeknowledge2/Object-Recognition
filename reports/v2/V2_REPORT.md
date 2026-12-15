# v2: a larger training set (Open Images) — report

> Copied from branch [`experiment/v2-openimages`](https://github.com/freeknowledge2/Object-Recognition/tree/experiment/v2-openimages), where the training code (`scripts/openimages/`, `training/`), the
> dataset split files (`datasets/splits/`) and the release package (`release/convnext_t160_oi_v2/`) live.

Date: 2026-12-15. Branch: `experiment/v2-openimages`. Frozen model: `convnext_t160_oi_v2_s42`
([manifest](../frozen/convnext_t160_oi_v2_s42.json)). Raw results:
[`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](../final_test_v2_convnext_t160_oi_v2_s42.json).

## Verdict

v2 is better than v1, but not on the number v1 was built for. On the official STL-10 test the two are tied
(98.95% vs 98.88%; the confidence intervals overlap, 84 vs 90 errors out of 8000). The gain shows up on images that do
not come from STL-10: +4.5 pp on CIFAR-10, +2.4 pp on Caltech-101, +1.7 pp on Imagewoof and +6.6 pp on held-out
Open Images crops. Robustness to corruptions is unchanged within noise (94.7% vs 94.4%). One metric got worse:
softmax-confidence OOD detection on Caltech (AUROC 0.983 vs 0.995). The OOD score the release actually uses
(Mahalanobis) is unchanged (0.9994 vs 0.9991).

The training ran without failures. Two things went wrong and were fixed before they could affect results: Kaggle
rejected the first kernel because the embedded code bundle was too large (7 MB), and the first final-test run stopped on
a missing directory before it read any test data. Both are visible in the commit history and in
[`reports/test_access_log.jsonl`](../test_access_log.jsonl).

## Dataset

STL-10 has 5,000 labelled 96×96 images. v2 adds **83,549 object crops from Open Images V7** (Google; annotations
CC BY 4.0, images CC BY 2.0) for the same ten classes: about 17× more labelled data, from a different photo collection,
at 192 px. Construction: human-verified bounding boxes, square crop with 10% context, no group/depiction boxes, objects
at least 12% of the image side, at most 12,000 crops per class (`scripts/openimages/`, list of every crop in
`datasets/splits/openimages_v1_subset.csv.gz`). Download and cropping took 14 minutes on 4 CPU cores.

Class balance is uneven: deer and monkey have about 2,000 crops each, truck 5,000, the rest 6,000–12,000.

Why this dataset: it keeps the ten classes, so all three models can be scored on the same test sets; it is 17× larger;
and the full set trains in about one hour on 2× T4, far inside the 30 h budget. Larger alternatives were rejected:
ImageNet-1k has no deer class, ImageNet-21k is about 1 TB, and CIFAR-10/CINIC-10 are 32×32 images.

### Leakage check

Open Images and STL-10 both draw from Flickr, and the check found exact copies of STL-10 test photos in Open Images
(examples in [`dedup_top_pairs_stl_test.jpg`](dedup_top_pairs_stl_test.jpg)). Every crop was embedded with an ImageNet
ResNet-50 and 3,677 crops were removed (`datasets/splits/openimages_v1_exclude.json`): training/validation crops with
cosine similarity ≥ 0.90 to any STL-10 test image or any Open Images test crop, and Open Images test crops that close to
any STL-10 training image. The threshold is deliberately loose, so it also removes many look-alikes that are not copies.
Copies that were re-cropped heavily enough to fall below 0.90 cannot be ruled out.

## Training method

Two candidates, trained in parallel on Kaggle (2× T4, DDP, AMP), both ConvNeXt-Tiny at 160 px:

- **N0, data only:** the v1 recipe unchanged (degradation augmentations, MixUp 0.2, RandomErasing 0.25, same learning
  rates). Measures what the data alone does.
- **N1, adapted recipe:** fine-tuning settings from the ConvNeXt paper (Liu et al., 2022) and LP-FT (Kumar et al., 2022)
  that matter more with 17× more data: head warm-up, layer-wise learning-rate decay 0.7 (top 2e-4), stochastic depth 0.1,
  weight EMA 0.9995, and square-root class-rebalanced sampling with STL-10 images weighted ×3 so the in-domain data is not
  drowned out.

Model selection used validation data only (500 STL-10 val images plus 2,185 Open Images val crops).

| Run | STL-10 val | OI val, balanced | Mean corrupted (val) | Val NLL |
|---|---|---|---|---|
| v1 recipe on STL-10 only (3 seeds) | 99.0–99.4% | n/a | 94.1–94.7% | — |
| N0 | 98.8% | 99.2% | 94.7% | 0.064 |
| **N1 seed 42** | 99.2% | 99.3% | 95.1% | 0.054 |
| N1 seeds 1 / 2 | 99.4% / 99.2% | 99.0% / 99.2% | 95.3% / 95.3% | 0.058 / 0.054 |

N1 won on every validation measure, and seeds 1 and 2 reproduced it. The checkpoint rule was fixed in advance, as for v1:
seed 42. Temperature (0.664) and the abstention threshold (95% coverage of STL-10 val) were set on validation data and
frozen before the test run.

GPU time: about 5 h of the 30 h weekly quota (N0 1.4 h, N1 1.2 h, two seeds 1.7 h, final test 0.3 h, one cancelled
test kernel).

## Final test (one run, all three models, same code and images)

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
The Open Images test favours v2, because v2 trained on other images from the same collection. Read it as "v2 learned
what it was given", not as an independent benchmark. CIFAR-10, Caltech-101 and Imagewoof are independent of all three
training sets and are the fairer evidence of better generalisation.

Robustness by corruption group (STL-10 test):

| Corruption group | v0 | v1 | v2 |
|---|---|---|---|
| blur | 49.28% | 95.27% | 95.46% |
| noise | 69.75% | 93.46% | 94.76% |
| occlusion | 54.46% | 92.10% | 91.61% |
| lowres | 45.28% | 93.46% | 94.55% |
| light | 87.34% | 98.37% | 98.54% |
| geometry | 55.06% | 90.63% | 90.47% |
Abstention at the frozen threshold: v2 keeps 95.8% of STL-10 test images (selective accuracy 99.54%) and accepts
0.07% of Caltech OOD images; v1 keeps 95.4% (99.55%) and accepts 0.00%.

### Per-class differences worth knowing

- **Truck on Open Images:** v1 recalled 48.5% and called 229 of 447 trucks "car"; v2 recalls 88.1% (51 still go to car).
  Likely cause: Open Images "Truck" includes many pickups, which are rare in STL-10.
- **Ship on Open Images:** 77.9% → 99.6%. Likely cause: small boats and canoes are rare in STL-10.
- **STL-10 test:** per-class recall moved by less than 1.5 pp in either direction; dog and horse are slightly lower than v1
  (98.5% vs 98.9%, 98.8% vs 99.2%), within the noise of 800 images per class.

## Limitations

- The STL-10 test is saturated (v1 and v2 both make fewer than 100 errors in 8,000), so it can no longer separate models.
- All models start from ImageNet-1k weights, and STL-10 itself comes from ImageNet; overlap between pretraining data and
  STL-10 test images cannot be excluded for any of the three models.
- Softmax confidence is a slightly weaker OOD signal than in v1; use the Mahalanobis `abstain` flag, as the release does.
- The v2 weights are not published. They are in the private Kaggle dataset `johnberret/or-v2-frozen` and in the project
  files; publishing needs the maintainer's decision (licence: Open Images images are CC BY 2.0 with per-image attribution,
  ImageNet terms still apply to the backbone).
