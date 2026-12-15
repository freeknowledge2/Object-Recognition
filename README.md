# STL-10 Object Recognition

Image classifier for the ten [STL-10](https://ai.stanford.edu/~acoates/stl10/) categories
(airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck), with a reproducible training and evaluation
pipeline, calibrated probabilities and an "unknown" (abstention) output for images that belong to none of the classes.

The repository contains two models:

| | Original model (v0) | Rebuilt model (v1) |
|---|---|---|
| Architecture | ResNet-50 + MLP head (`SmartModel`), 96×96 input | ConvNeXt-Tiny + linear head, 160×160 input |
| STL-10 test accuracy (8000 images) | 91.96% [91.37–92.56] ¹ | **98.88%** [98.63–99.09] ² |
| Mean accuracy on corrupted test images | 68.1% | **94.4%** |
| CIFAR-10, 9 mapped classes | 33.2% | **91.2%** |
| OOD detection, Caltech-101 (AUROC) | 0.695 (MSP) | **0.999** (Mahalanobis) |
| Weights | `best_model_STL10.pt` (Git LFS, in this repository) | **not included, not published** (see [Weights](#weights)) |

¹ The original checkpoint was selected on the test set by its author, so this number is optimistic by construction.
² Measured once, after the recipe, checkpoint, temperature and abstention threshold were frozen
([`reports/frozen/`](reports/frozen/)). 95% bootstrap confidence intervals in brackets.

All numbers above are measured; sources are listed in [Results](#results). Read the
[caveats](#limitations) before comparing them with other work.

---

## Contents

- [Quick start](#quick-start)
- [Weights](#weights)
- [Usage](#usage)
- [Results](#results)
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
| `best_model.pt` | rebuilt (v1), `state_dict` only | **not distributed yet** | ~106 MB | `3b4af95e…` (full hash in [`model_config.yaml`](release/convnext_t160_v1/model_config.yaml)) |

**The v1 weights are deliberately not in this repository and have not been published anywhere.** The distribution
channel has not been decided, and their licence status requires legal review (see the
[model card](release/convnext_t160_v1/model_card.md#licence-and-terms--status-requires-legal-review)). There is no
download link. Everything else needed to use them (configuration, preprocessing, class mapping, calibration and OOD
statistics) is in [`release/convnext_t160_v1/`](release/convnext_t160_v1/).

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

### Rebuilt model (v1) — once the weights are available

Put `best_model.pt` in a copy of `release/convnext_t160_v1/`, then:

```bash
python -m release.predict --model-dir path/to/convnext_t160_v1 image1.jpg image2.png
python -m release.predict --model-dir path/to/convnext_t160_v1 image1.jpg --json
```

From Python:

```python
from PIL import Image
from release.predict import Predictor

predictor = Predictor("path/to/convnext_t160_v1")          # device="cuda" for GPU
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
├── release/            v1 release package (no weights), inference CLI/API, release builder, reproduction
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

Expected without the v1 weights and the dataset: **15 passed, 3 skipped**. The skipped tests need external files and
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

## Licence

The code is released under the [MIT License](LICENSE). The licence status of the model weights (v0 and v1) is **not
determined**: they derive from ImageNet-pretrained torchvision weights and from STL-10, whose images come from ImageNet,
whose terms allow non-commercial research and educational use. See the
[model card](release/convnext_t160_v1/model_card.md) and obtain legal advice before any commercial use.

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
