# STL-10 Object Recognition

Image classifier for the ten [STL-10](https://ai.stanford.edu/~acoates/stl10/) categories
(airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck), with a reproducible training and evaluation
pipeline, calibrated probabilities and an "unknown" (abstention) output for images that belong to none of the classes.

The repository describes three models:

| | Original model (v0) | Release model (v1) | v2 (+ Open Images) |
|---|---|---|---|
| Architecture | ResNet-50 + MLP head (`SmartModel`), 96×96 input | ConvNeXt-Tiny + linear head, 160×160 input | same as v1 |
| Training data | STL-10 train set | STL-10 train set (4,500 train + 500 val) | STL-10 + 83,549 Open Images V7 crops ³ |
| STL-10 test accuracy (8000 images) | 91.96% [91.37–92.56] ¹ | 98.88% [98.62–99.09] ² | **98.95%** [98.74–99.17] ² |
| Mean accuracy on corrupted test images | 68.1% | 94.4% | **94.7%** |
| CIFAR-10, 9 mapped classes | 33.2% | 91.2% | **95.7%** |
| Caltech-101, in-class images | 82.3% | 96.6% | **99.0%** |
| Imagewoof dog breeds → "dog" | 63.9% | 95.7% | **97.4%** |
| Open Images test crops, balanced ⁴ | 78.9% | 91.6% | **98.2%** |
| OOD detection, Caltech-101 (AUROC) | 0.695 (MSP) | 0.999 (Mahalanobis) | **0.999** (Mahalanobis) |
| Weights | `best_model_STL10.pt` (Git LFS, in this repository) | [Hugging Face: `jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) | [`release/convnext_t160_v2/model_fp16.safetensors`](release/convnext_t160_v2/) (in this repository, no LFS needed) |

¹ The original checkpoint was selected on the test set by its author, so this number is optimistic by construction.
² Measured once per model, after the recipe, checkpoint, temperature and abstention threshold were frozen
([`reports/frozen/`](reports/frozen/)). All three columns come from one run that scored the three models with the same
code on the same images ([`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](reports/final_test_v2_convnext_t160_oi_v2_s42.json)).
95% bootstrap confidence intervals in brackets. On STL-10, v1 and v2 are tied: the intervals overlap (90 vs 84 errors).
³ Crops that were near-duplicates of STL-10 test images were removed first; see the [v2 report](reports/v2/V2_REPORT.md).
⁴ v2 was trained on other images from Open Images, so this row favours v2. CIFAR-10, Caltech-101 and Imagewoof are
independent of all three training sets and are the fairer comparison.

All numbers above are measured; sources are listed in [Results](#results), and the charts are in
[Comparison figures](#comparison-figures). Read the [caveats](#limitations) before comparing them with other work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/01_headline_accuracy-dark.png">
  <img alt="Accuracy of v0, v1 and v2 on STL-10 and four other test sets" src="reports/figures/01_headline_accuracy.png" width="100%">
</picture>

---

## Contents

- [Quick start](#quick-start)
- [Weights](#weights)
- [Usage](#usage)
- [Results](#results)
- [Comparison figures](#comparison-figures)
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
| `release/convnext_t160_v2/model_fp16.safetensors` | v2 (+ Open Images), `state_dict` in float16 | this repository, plain git (no LFS) | 55,674,348 B | `f77d568ac87839a6e3882188bca8300b3beae154f9c400b30f39574aac6f3ba9` |

The v1 weights sit next to the rest of the release package (configuration, preprocessing, class mapping, calibration
and OOD statistics) in [`release/convnext_t160_v1/`](release/convnext_t160_v1/); download `best_model.pt` into that directory (see
[Quick start](#quick-start)) and it becomes a complete model directory. The whole package, weights included, is published
on Hugging Face as [`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160); download it without cloning this repository:

```bash
pip install huggingface_hub
huggingface-cli download jd73ydjia/stl10-convnext-tiny-160 --local-dir convnext_t160_v1
```

**v2 weights** are in this repository: [`release/convnext_t160_v2/`](release/convnext_t160_v2/) is a complete model
directory (weights, configuration, preprocessing, class mapping, calibration and OOD statistics), ready to use right
after `git clone`, without Git LFS or Hugging Face. The weights are stored as float16 safetensors (55.7 MB) so they fit
in git without LFS; `release/predict.py` casts them back to float32. They are the trained fp32 weights rounded to
float16 (largest per-weight change 0.0019). v2's training code is on the branch
[`experiment/v2-openimages`](https://github.com/freeknowledge2/Object-Recognition/tree/experiment/v2-openimages);
the model is described in the [v2 report](reports/v2/V2_REPORT.md).

**Licence of the v1 and v2 weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial), chosen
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

### v2 model (recommended for photos that are not from STL-10)

No download step: the weights are in the repository.

```bash
python -m release.predict --model-dir release/convnext_t160_v2 image1.jpg image2.png
```

```python
predictor = Predictor("release/convnext_t160_v2")
```

Same output format as v1; `probability` uses T = 0.664. See the [v2 model card](release/convnext_t160_v2/model_card.md).

## Results

Official STL-10 test set (8000 images) and external sets, all three models evaluated on identical images in one run of
[`evaluation/final_test.py`](evaluation/final_test.py):

| Metric | v0 (ResNet-50 @96) | v1 (ConvNeXt-Tiny @160) | v2 (ConvNeXt-Tiny @160 + Open Images) |
|---|---|---|---|
| Accuracy [95% CI] | 91.96% [91.37–92.56] | 98.88% [98.62–99.09] | **98.95%** [98.74–99.17] |
| Macro-F1 | 0.920 | 0.989 | **0.990** |
| Errors out of 8000 | 643 | 90 | **84** |
| Mean accuracy, corrupted copies (blur, noise, occlusion, low resolution, geometry, lighting) | 68.1% | 94.4% | **94.7%** |
| CIFAR-10, 9 mapped classes, 9000 images | 33.2% | 91.2% | **95.7%** |
| Caltech-101 in-class images, 1528 | 82.3% | 96.6% | **99.0%** |
| Imagewoof dog breeds → "dog", 3929 | 63.9% | 95.7% | **97.4%** |
| Open Images test crops, balanced accuracy, 4529 (favours v2) | 78.9% | 91.6% | **98.2%** |
| ECE | 0.064 (uncalibrated) | 0.005 (temperature-scaled) | **0.004** (temperature-scaled) |
| OOD, Caltech-101 AUROC: max-softmax / Mahalanobis | 0.695 / n/a | **0.995** / 0.999 | 0.983 / **0.999** |

v2 does not beat v1 on the STL-10 test, which is saturated; its gain is on images that do not come from STL-10. One
metric got worse: v2's max-softmax OOD score on Caltech (0.983 vs 0.995). The detector the release uses (Mahalanobis) is
unchanged. Details, dataset construction and the leakage check are in the [v2 report](reports/v2/V2_REPORT.md).

Per-class precision/recall, robustness by corruption type and OOD metrics:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Primary sources:
[`release/convnext_t160_v1/evaluation_report.md`](release/convnext_t160_v1/evaluation_report.md),
[`reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json`](reports/final_test_convnext_t160_degr_mixup_re_s42_v1.json),
[`reports/baseline_original_test.json`](reports/baseline_original_test.json),
[`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](reports/final_test_v2_convnext_t160_oi_v2_s42.json). The full experiment log (all candidates,
validation only) is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Comparison figures

Original model (v0), release model (v1) and v2. Every chart is drawn by
[`reports/figures/make_comparison_figures.py`](reports/figures/make_comparison_figures.py) from the measured result files
listed in [Results](#results); nothing is re-measured or estimated, and the sealed test set is not read again. Each chart
exists in a light and a dark version and follows your GitHub theme. Regenerate with
`python reports/figures/make_comparison_figures.py` (needs `matplotlib`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/02_per_class-dark.png">
  <img alt="Per-class recall and precision of v0 and v1" src="reports/figures/02_per_class.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/03_confusion_matrices-dark.png">
  <img alt="Confusion matrices of v0 and v1, errors only" src="reports/figures/03_confusion_matrices.png" width="100%">
</picture>

The largest remaining error is car → truck for both v1 (16 images) and v2 (13 images).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/04_robustness_per_corruption-dark.png">
  <img alt="Accuracy of v0 and v1 on 25 corrupted copies of the test set" src="reports/figures/04_robustness_per_corruption.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/05_degradation_curves-dark.png">
  <img alt="Accuracy as blur, low resolution, noise, occlusion, rotation and JPEG compression get stronger" src="reports/figures/05_degradation_curves.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/06_calibration_confidence-dark.png">
  <img alt="Calibration metrics and confidence versus accuracy under corruption" src="reports/figures/06_calibration_confidence.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/07_ood_detection-dark.png">
  <img alt="Out-of-distribution detection, AUROC and FPR at 95% TPR" src="reports/figures/07_ood_detection.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/08_training_curves-dark.png">
  <img alt="Training curves of v0 and v1" src="reports/figures/08_training_curves.png" width="100%">
</picture>

v1's and v2's train accuracy is measured on MixUp / erased images, so it is lower by design.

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
├── datasets/           STL-10 loading and hashes, frozen train/val split, transforms, data QC, external sets
├── models/             model factory (ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny) and the original SmartModel
├── training/           training (CPU / single GPU / DDP), validation report, hardware benchmark
├── evaluation/         metrics, calibration, OOD, robustness, one-shot final test, baseline reproduction
├── release/            v1 package (weights on Hugging Face), v2 package with weights, inference CLI/API, builder
├── experiments/        per-run configs, histories and validation reports (no checkpoints)
├── reports/            audits, frozen manifest, final test results, test access log
├── kaggle/job.py       helper that runs a command on Kaggle GPUs at an exact commit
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

- STL-10 images come from ImageNet and all backbones are ImageNet-pretrained, so absolute accuracies may be optimistic.
  The data QC found 22 test images that are near-duplicates of labelled training images. Comparisons between the
  models on identical images remain valid.
- Open Images contains exact copies of some STL-10 test photos. They were removed from v2's training data with a loose
  similarity threshold, but heavily re-cropped copies cannot be ruled out.
- The v0 test number is optimistic: its checkpoint was chosen on the test set.
- v1 abstains on about 5% of genuine STL-10 images at the frozen threshold; a different operating point needs a new
  threshold chosen on validation data.
- v1 and v2 weak spots: vertical flips (82% / 83%), 50% occlusion (88% / 87%), JPEG quality 10 (89% / 90%).
- Images outside the ten classes are rejected, not recognised.

## Licence

The code is released under the [MIT License](LICENSE).

The **v1 weights** (published on Hugging Face) are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with attribution. They derive
from ImageNet-pretrained torchvision weights and from STL-10, whose images come from ImageNet, whose terms allow
non-commercial research and educational use; the maintainer has not obtained a legal opinion, so the non-commercial
licence is the conservative choice. The **v2 weights** (in [`release/convnext_t160_v2/`](release/convnext_t160_v2/)) use
the same licence, CC BY-NC 4.0, for the same reason; v2's extra training images come from Open Images (CC BY 2.0, with
per-image authors listed in the Open Images metadata). The licence status of the **v0 weights** is not determined. See the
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
