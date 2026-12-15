# STL-10 Object Recognition

[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)
[![Hugging Face v1](https://img.shields.io/badge/weights%20v1-Hugging%20Face-yellow.svg)](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)

Image classifier for the ten [STL-10](https://ai.stanford.edu/~acoates/stl10/) categories
(airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck), with a reproducible training and evaluation
pipeline, calibrated probabilities and an "unknown" (abstention) output for images that belong to none of the classes.

![Three models on the same test sets](reports/figures_v2/09_three_models_accuracy.png)

The repository contains three generations of the model, all scored by the same code on the same test images:

| | Original (v0) | Release v1 | v2 (this branch) |
|---|---|---|---|
| Architecture | ResNet-50 + MLP head, 96×96 | ConvNeXt-Tiny, 160×160 | ConvNeXt-Tiny, 160×160 |
| Training data | STL-10, 5,000 images | STL-10, 4,500 images | STL-10 4,500 + Open Images 83,549 crops |
| STL-10 test accuracy (8000) | 91.96% ¹ | 98.88% [98.62–99.09] | **98.95%** [98.74–99.17] |
| Open Images test, balanced accuracy (4529) ² | 78.9% | 91.6% | **98.2%** |
| CIFAR-10, 9 mapped classes | 33.2% | 91.2% | **95.7%** |
| Caltech-101 in-class / Imagewoof | 82.3% / 63.9% | 96.6% / 95.7% | **99.0% / 97.4%** |
| Mean accuracy on 25 corruptions | 68.1% | 94.4% | **94.7%** |
| OOD detection, Caltech (AUROC) | 0.695 (MSP) | 0.999 (Mahalanobis) | 0.999 (Mahalanobis) |
| Weights | `best_model_STL10.pt` (Git LFS) | [Hugging Face](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) | not published yet ³ |

¹ The original checkpoint was selected on the test set by its author, so this number is optimistic by construction.
v1 and v2 were each tested once, after the recipe, checkpoint, temperature and abstention threshold were frozen
([`reports/frozen/`](reports/frozen/)). 95% bootstrap confidence intervals in brackets.
² Open Images test crops come from the same collection as v2's extra training data, which favours v2.
³ Kept in a private Kaggle dataset until the maintainer decides on distribution and licence.

**What v2 changed and whether it helped:** v2 ties v1 on the STL-10 test (the set is saturated: 84 vs 90 errors) and
is better on every set that does not come from STL-10. Softmax-confidence OOD detection got slightly worse (0.983 vs
0.995 AUROC). Write-up: [`reports/v2/V2_REPORT.md`](reports/v2/V2_REPORT.md).

![Sample predictions of v2](reports/figures_v2/12_sample_predictions.png)

---

## Contents

- [Quick start](#quick-start)
- [Weights](#weights)
- [Usage](#usage)
- [Results](#results)
- [v2: three-model comparison](#v2-three-model-comparison)
- [Comparison figures (v0 vs v1)](#comparison-figures-v0-vs-v1)
- [Reproducing the work](#reproducing-the-work)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Limitations](#limitations)
- [Licence](#licence)
- [Citation](#citation)

## Quick start

Requirements: Python 3 (tested with 3.13), [Git LFS](https://git-lfs.com/). A GPU is optional for inference.

```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
git lfs install && git lfs pull          # downloads best_model_STL10.pt (~297 MB)

# v1 weights from Hugging Face, into the release package directory:
pip install huggingface_hub
huggingface-cli download jd73ydjia/stl10-convnext-tiny-160 best_model.pt --local-dir release/convnext_t160_v1

python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-release.txt   # pinned versions used for the release and the tests
```

Classify an image with the original model:

```bash
python predict_simple.py path/to/image.jpg
```

## Weights

| File | Model | Where | Size | SHA-256 |
|---|---|---|---|---|
| `best_model_STL10.pt` | original (v0) | this repository, Git LFS | 296,798,132 B | `f49f4304…aa76db21` |
| `checkpoints/baseline_original.pt` | original (v0), preserved copy for the evaluation pipeline | this repository, same LFS object | 296,798,132 B | `f49f4304…aa76db21` |
| `best_model.pt` | rebuilt (v1), `state_dict` only | [Hugging Face](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) (not in git) | 111,379,527 B | `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe` |
| `best_model.pt` | v2, `state_dict` only | not published (private Kaggle dataset); package without weights in [`release/convnext_t160_oi_v2/`](release/convnext_t160_oi_v2/) | 111,379,527 B | `90b354d4314746fdda6cff3055c03977e3107ee5d98aafaa756230ab0e4d4f13` |

The v1 weights sit next to the rest of the release package (configuration, preprocessing, class mapping, calibration
and OOD statistics) in [`release/convnext_t160_v1/`](release/convnext_t160_v1/); download `best_model.pt` into that directory (see
[Quick start](#quick-start)) and it becomes a complete model directory. The whole package, weights included, is published
on Hugging Face as [`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160); download it without cloning this repository:

```bash
pip install huggingface_hub
huggingface-cli download jd73ydjia/stl10-convnext-tiny-160 --local-dir convnext_t160_v1
```

**Licence of the v1 weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial), chosen
by the maintainer because the training data and the pretrained backbone derive from ImageNet. See [Licence](#licence).

If `git lfs pull` was skipped, `best_model_STL10.pt` is a ~130-byte text pointer and loading it fails with an unpickling
error. Run `git lfs pull` to fetch the real file.

## Usage

### Original model (v0)

```bash
python predict_simple.py path/to/image.jpg    # top predictions in the terminal
python gui_classifier.py                      # desktop GUI (Tkinter, needs a display)
```

Preprocessing: resize to 96×96 without keeping the aspect ratio, STL-10 mean/std normalisation. The original model has
no "unknown" output: it always picks one of the ten classes, even for noise or unrelated images.

### Rebuilt model (v1)

After downloading `best_model.pt` into `release/convnext_t160_v1/` (see [Quick start](#quick-start)):

```bash
python -m release.predict --model-dir release/convnext_t160_v1 image1.jpg image2.png
python -m release.predict --model-dir release/convnext_t160_v1 image1.jpg --json
```

From Python:

```python
from PIL import Image
from release.predict import Predictor

predictor = Predictor("release/convnext_t160_v1")          # device="cuda" for GPU
result = predictor([Image.open("image.jpg")])[0]
# {'class': 'dog', 'probability': 0.97, 'abstain': False, 'ood_score': ..., 'probs': {...}}
```

`probability` is temperature-calibrated (T = 0.567, fitted on validation data). `abstain: True` means the image looks
unlike the training classes and should be treated as "unknown"; at the frozen threshold about 5% of genuine STL-10
images are also rejected. See [`docs/API.md`](docs/API.md) for details.

## Results

Official STL-10 test set (8000 images), both models evaluated on identical images by
[`evaluation/final_test.py`](evaluation/final_test.py):

| Metric | v1 (ConvNeXt-Tiny @160) | v0 (ResNet-50 @96) |
|---|---|---|
| Accuracy [95% CI] | **98.88%** [98.63–99.09] | 91.96% [91.37–92.56] |
| Macro-F1 | 0.989 | 0.920 |
| Worst-class recall | cat 97.4% | dog 84.1% |
| Mean accuracy, corrupted copies (blur, noise, occlusion, low resolution, geometry, lighting) | 94.4% | 68.1% |
| CIFAR-10, 9 mapped classes, 9000 images | 91.2% | 33.2% |
| Caltech-101 in-class images, 1528 | 96.6% | 82.3% |
| Imagewoof dog breeds → "dog", 3929 | 95.7% | 63.9% |
| ECE | 0.005 (temperature-scaled) | 0.064 (uncalibrated) |

Per-class precision/recall, robustness by corruption type and OOD metrics:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Primary sources:
[`release/convnext_t160_v1/evaluation_report.md`](release/convnext_t160_v1/evaluation_report.md),
[`reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json`](reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json),
[`reports/baseline_original_test.json`](reports/baseline_original_test.json). The full experiment log (all candidates,
validation only) is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

## v2: three-model comparison

v2 keeps the v1 architecture and input size and changes the training data and the fine-tuning recipe:

- **Data:** 83,549 object crops from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) for the
  same ten classes, added to the 4,500 STL-10 training images. Built by [`scripts/openimages/`](scripts/openimages/),
  loaded by [`datasets/openimages.py`](datasets/openimages.py). Open Images turned out to contain copies of STL-10 test
  photos; 3,677 near-duplicates were removed before training ([`datasets/splits/openimages_v1_exclude.json`](datasets/splits/openimages_v1_exclude.json)).
- **Recipe:** layer-wise learning-rate decay, stochastic depth, weight EMA and class-rebalanced sampling
  ([`configs/v2_oi_improved.yaml`](configs/v2_oi_improved.yaml)). A run with the unchanged v1 recipe on the same data
  ([`configs/v2_oi_v1recipe.yaml`](configs/v2_oi_v1recipe.yaml)) was worse on every validation measure.
- **Cost:** about 50 minutes per training run on Kaggle 2× T4; about 5 GPU-hours for the whole experiment.

All charts below are drawn by [`reports/figures_v2/make_v2_figures.py`](reports/figures_v2/make_v2_figures.py) from
[`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](reports/final_test_v2_convnext_t160_oi_v2_s42.json), a single run
of [`evaluation/final_test_v2.py`](evaluation/final_test_v2.py) that scored all three models.

**Per-class recall.** On STL-10 v1 and v2 are within 1.5 pp on every class. On Open Images, v1 mistakes half of the trucks
for cars and misses a fifth of the ships; v2 fixes most of both.

![Per-class recall](reports/figures_v2/10_three_models_per_class.png)

**Robustness by corruption group** (STL-10 test images with noise, blur, JPEG, low resolution, occlusion, geometry and
lighting changes). v2 and v1 are within 1.3 pp of each other in every group.

![Robustness by corruption group](reports/figures_v2/11_three_models_robustness.png)

**Near-duplicates found between Open Images and the STL-10 test set** (left: Open Images crop, right: STL-10 test image,
cosine similarity below). These are the 12 closest pairs; 3,677 crops were excluded in total.

![Near-duplicate pairs](reports/v2/dedup_top_pairs_stl_test.jpg)

Reproduce (Kaggle 2× T4, private datasets as in [`kaggle/v2_run.sh`](kaggle/v2_run.sh)):

```bash
bash kaggle/v2_run.sh configs/v2_oi_improved.yaml N1_oi_improved          # train + validation report
bash kaggle/v2_final_test.sh                                                # one-shot test, all three models
python reports/figures_v2/make_v2_figures.py reports/final_test_v2_convnext_t160_oi_v2_s42.json
```

## Comparison figures (v0 vs v1)

Before (original v0, ResNet-50 @96) vs after (rebuilt v1, ConvNeXt-Tiny @160). Every chart is drawn from the measured
result files listed above by [`reports/figures/make_comparison_figures.py`](reports/figures/make_comparison_figures.py);
nothing is re-measured or estimated, and the sealed test set is not read again. Regenerate with
`python reports/figures/make_comparison_figures.py` (needs `matplotlib`).

**Accuracy on STL-10 and on three external sets, with 95% bootstrap intervals**

![Headline accuracy](reports/figures/01_headline_accuracy.png)

**Per-class recall and precision.** The original model's weakest classes were dog, cat and monkey; v1 is above 97% recall
on every class.

![Per-class recall and precision](reports/figures/02_per_class.png)

**Confusion matrices (errors only).** 643 → 90 misclassified test images; the cat/dog/monkey confusions of v0 mostly disappear.
The largest remaining v1 error is car → truck (16).

![Confusion matrices](reports/figures/03_confusion_matrices.png)

**Robustness to 25 corruptions** of the test images (noise, JPEG, blur, low resolution, occlusion, geometry, lighting).

![Robustness per corruption](reports/figures/04_robustness_per_corruption.png)

**Degradation curves:** accuracy as each corruption gets stronger.

![Degradation curves](reports/figures/05_degradation_curves.png)

**Calibration.** Left: probability quality on the clean test set. Right: under corruption the original model keeps
~80% confidence while its accuracy falls to 22–40%; v1 stays close to the diagonal except for upside-down images.

![Calibration and confidence](reports/figures/06_calibration_confidence.png)

**Out-of-distribution detection** (images of other categories, noise and textures).

![OOD detection](reports/figures/07_ood_detection.png)

**Training curves.** v0 was trained for 100 epochs and its checkpoint was chosen on the test set; v1 early-stops on a
held-out validation split. v1's train accuracy is measured on MixUp/erased images and is not comparable with v0's.

![Training curves](reports/figures/08_training_curves.png)

## Reproducing the work

Install the training dependencies (`pip install -r requirements-train.txt`) and see [`docs/TRAINING.md`](docs/TRAINING.md).
In short:

```bash
python -m datasets.quality --data $STL10                     # data QC; the frozen split is already committed
python -m training.train_ddp --config configs/convnext_degrade.yaml --data $STL10 \
    --set aug.mixup=0.2 aug.random_erasing=0.25 seed=42 --out runs/v1_repro
python -m training.validate --run runs/v1_repro --data $STL10
```

The release was trained on 2× NVIDIA T4 (64 images per GPU). A retrained checkpoint is a **new model**: its hash differs
from the frozen release, `release.build_release` refuses it, and its results must not be reported as v1's.

The official test set is sealed in code: `datasets.stl10.load_split("test")` raises unless called by
`evaluation/final_test.py` (one shot per frozen manifest, logged in
[`reports/test_access_log.jsonl`](reports/test_access_log.jsonl)) or by the baseline reproduction script.

## Repository layout

```
├── predict_simple.py, gui_classifier.py, test_gui.py   original model: CLI, GUI, GUI start-up check
├── best_model_STL10.pt                                  original weights (Git LFS)
├── checkpoints/baseline_original.pt                     preserved copy of the original weights (same LFS object)
├── configs/            training configurations (YAML, with `base:` inheritance)
├── datasets/           STL-10 and Open Images loading, frozen splits and exclusion list, transforms, data QC, external sets
├── models/             model factory (ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny) and the original SmartModel
├── training/           training (CPU / single GPU / DDP), validation report, hardware benchmark
├── evaluation/         metrics, calibration, OOD, robustness, one-shot final test, baseline reproduction
├── release/            v1 and v2 release packages (no weights), inference CLI/API, release builder, reproduction
├── experiments/        per-run configs, histories and validation reports (no checkpoints)
├── reports/            audits, frozen manifests, final test results, test access log, figures, v2 report
├── kaggle/             job.py (runs a command on Kaggle GPUs at an exact commit), v2 run and final-test scripts
├── scripts/openimages/ builds the Open Images crop dataset from the official annotations
├── tests/              pytest suite
└── docs/               training guide, API reference, benchmarks
```

Details: [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md).

## Testing

```bash
pip install -r requirements-release.txt
pytest -q tests
```

Expected without `RELEASE_WEIGHTS` and the dataset: **15 passed, 3 skipped**. To run the release tests with the
downloaded v1 weights: `RELEASE_WEIGHTS=release/convnext_t160_v1/best_model.pt pytest -q tests`. The skipped tests need external files and
say so in their skip reason:

| Test | Runs when |
|---|---|
| `test_pipeline.py::test_data_hashes` | `STL10_DIR` points to the extracted `stl10_binary` directory |
| `test_release.py::test_predictor_outputs` | `RELEASE_WEIGHTS` points to the v1 `best_model.pt` |
| `test_release.py::test_predictor_on_val_images` | both `RELEASE_WEIGHTS` and `STL10_DIR` are set |

## Limitations

- STL-10 images come from ImageNet and both backbones are ImageNet-pretrained, so absolute accuracies may be optimistic.
  The data QC found 22 test images that are near-duplicates of labelled training images. Comparisons between the two
  models on identical images remain valid.
- The v0 test number is optimistic: its checkpoint was chosen on the test set.
- v1 abstains on about 5% of genuine STL-10 images at the frozen threshold; a different operating point needs a new
  threshold chosen on validation data.
- v1 weak spots: vertical flips (82%), 50% occlusion (88%), JPEG quality 10 (89%).
- Images outside the ten classes are rejected, not recognised.
- v2: the Open Images test favours v2 (same collection as its extra training data); near-duplicate removal used a
  similarity threshold and cannot exclude heavily re-cropped copies of STL-10 test images; softmax-confidence OOD
  detection is weaker than v1 (Caltech AUROC 0.983 vs 0.995), so use the `abstain` flag.

## Licence

The code is released under the [MIT License](LICENSE).

The **v1 weights** (published on Hugging Face) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with attribution. They derive
from ImageNet-pretrained torchvision weights and from STL-10, whose images come from ImageNet, whose terms allow
non-commercial research and educational use; the maintainer has not obtained a legal opinion, so the non-commercial
licence is the conservative choice. The licence status of the **v0 weights** is not determined. No licence has been chosen for the **v2 weights**, which
are not published; Open Images annotations are CC BY 4.0 and its images are listed as CC BY 2.0. See the
[model card](release/convnext_t160_v1/model_card.md).

## Citation

```bibtex
@software{freeknowledge2_object_recognition,
  author = {freeknowledge2},
  title  = {STL-10 Object Recognition},
  year   = {2026},
  url    = {https://github.com/freeknowledge2/Object-Recognition}
}
```

Please also cite STL-10: Adam Coates, Honglak Lee, Andrew Y. Ng. *An Analysis of Single-Layer Networks in Unsupervised
Feature Learning.* AISTATS 2011.

## Contributing and support

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Questions and bug reports: [GitHub issues](https://github.com/freeknowledge2/Object-Recognition/issues).
Security issues: see [`SECURITY.md`](SECURITY.md).
