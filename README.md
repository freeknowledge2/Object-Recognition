# STL-10 Object Recognition

[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/jd73ydjia/stl10-object-recognition)

**[Try it in your browser](https://huggingface.co/spaces/jd73ydjia/stl10-object-recognition)**: upload a photo and get class probabilities, or "unknown" if it looks unlike the ten classes.

![A cat is classified as cat; a cup of coffee and a rocket are answered with unknown](docs/img/demo.gif)

Output of the released v2 model on three example images from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html).

Image classifiers for the ten [STL-10](https://ai.stanford.edu/~acoates/stl10/) classes, with temperature-scaled
probabilities and Mahalanobis out-of-distribution abstention. The repository contains the training and evaluation
pipeline, the released models and the measured results of every experiment.

### What's new

* **v2**: ConvNeXt-T @160 trained on STL-10 plus 83,549 Open Images V7 crops. Six fewer errors than v1 on the 8,000
  STL-10 test images (84 vs 90), and higher accuracy on photos from other sources (CIFAR-10 95.7% vs 91.2%, Caltech-101
  99.0% vs 96.6%, Open Images 98.2% vs 91.4%). Weights in
  [`release/convnext_t160_v2/`](release/convnext_t160_v2/) (Git LFS).
* All released models and 31 baseline runs with benchmarks: [`MODEL_ZOO.md`](MODEL_ZOO.md).
* The calibration and abstention recipe is also available as a small standalone library, NumPy only and not tied to
  STL-10: [abstainkit](https://github.com/freeknowledge2/abstainkit).

## Installation

Python 3 (tested with 3.13) and [Git LFS](https://git-lfs.com/). A GPU is optional for inference.

```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
git lfs install
git lfs pull --include "release/convnext_t160_v2/*"   # v2 weights, 111 MB

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements-release.txt               # inference and tests
pip install -r requirements-train.txt                 # training (optional)
```

If loading fails with an unpickling error, `best_model.pt` is still a Git LFS pointer: run `git lfs pull`.

## Getting started

Inference from the command line:

```bash
python -m release.predict --model-dir release/convnext_t160_v2 photo.jpg other.png
# photo.jpg: dog  p=0.999  (top class: dog, ood_score=-1813.4)
python -m release.predict --model-dir release/convnext_t160_v2 --json photo.jpg
```

Inference from Python:

```python
from PIL import Image
from release.predict import Predictor

model = Predictor("release/convnext_t160_v2", device="cpu")   # or "cuda"
out = model([Image.open("photo.jpg")])[0]
out["class"], out["probability"], out["abstain"]
```

`probability` is temperature-scaled. `ood_score` is the negative squared Mahalanobis distance to the nearest class mean, so
higher means more typical. `abstain=True` means the score is below the frozen threshold, which was set to accept 95% of the
validation images. Treat such an input as unknown. About 4% of genuine STL-10 test images are rejected too, and an image
of something else can still be accepted.
API reference: [`docs/API.md`](docs/API.md).

Training and evaluation (details in [`docs/TRAINING.md`](docs/TRAINING.md)):

```bash
python -m datasets.quality --data $STL                                    # data QC + frozen split
python -m training.train_ddp --config configs/convnext_degrade.yaml --data $STL --out experiments/<run>
python -m training.validate --run experiments/<run> --data $STL --ext $EXT
python -m evaluation.final_test --manifest reports/frozen/<id>.json --data $STL --ext $EXT   # once per frozen manifest
pytest -q tests
```

## Model Zoo and Baselines

STL-10 official test set (8,000 images), plain top-1 accuracy over all images unless noted. Inference: one T4, fp16.
Full tables (per class, robustness by corruption, OOD metrics, all baselines with training cost): [`MODEL_ZOO.md`](MODEL_ZOO.md).

| name | backbone | input | params | inference bs1 | STL-10 | corrupted mean | CIFAR-10 (9 cls) | Caltech-101 | Open Images | OOD AUROC | weights |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v0 | R-50 + MLP head | 96 | 24.7 M | — | 91.96 | 68.1 | 33.2 | 82.3 | 78.5 | — | [LFS](best_model_STL10.pt) |
| [v1](release/convnext_t160_v1/model_card.md) | ConvNeXt-T | 160 | 27.8 M | 6.9 ms | 98.88 | 94.4 | 91.2 | 96.6 | 91.4 | 0.999 | [HF](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) |
| [**v2**](release/convnext_t160_v2/model_card.md) | ConvNeXt-T | 160 | 27.8 M | 6.9 ms | **98.95** | **94.7** | **95.7** | **99.0** | **98.2** | 0.999 | [LFS](release/convnext_t160_v2/best_model.pt) |

All three were scored in one joint run of the same code on the same images
([`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](reports/final_test_v2_convnext_t160_oi_v2_s42.json)).
v1 had already been scored once on its own ([access log](reports/test_access_log.jsonl)). On STL-10, v2 makes 84 errors and
v1 makes 90, a difference of 0.075 percentage points. Per-image predictions were not stored, so there is no paired test; the
data show neither a difference nor equivalence. Open Images is plain accuracy; balanced accuracy is 78.9 / 91.6 / 98.2.
v0 was selected on the test set by its author,
so its score is optimistic. OOD AUROC: Mahalanobis score, Caltech-101 categories never used for model selection.

<details>
<summary>Weight files and checksums</summary>

| file | model | size | SHA-256 |
|---|---|---|---|
| `release/convnext_t160_v2/best_model.pt` | v2 | 111,379,527 B | `90b354d4314746fdda6cff3055c03977e3107ee5d98aafaa756230ab0e4d4f13` |
| `best_model.pt` on Hugging Face | v1 | 111,379,527 B | `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe` |
| `best_model_STL10.pt`, `checkpoints/baseline_original.pt` | v0 | 296,798,132 B | `f49f4304…aa76db21` |

v1: `huggingface-cli download jd73ydjia/stl10-convnext-tiny-160 best_model.pt --local-dir release/convnext_t160_v1`.
v0: `python predict_simple.py photo.jpg` (no calibration, no abstention).

</details>

## Repository layout

```
configs/      training configurations       evaluation/   metrics, calibration, OOD, robustness, sealed final test
datasets/     data loading, frozen split, QC release/      model packages, inference CLI and API
models/       model factory                 reports/      audits, frozen manifests, test results, figures
training/     training and validation       experiments/  config, history and validation report of every run
tools/        MODEL_ZOO.md generator        tests/        pytest suite
```

Protocol and experiment registry: [`EXPERIMENTS.md`](EXPERIMENTS.md). Detailed v0/v1 comparison:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Charts: [`docs/FIGURES.md`](docs/FIGURES.md). How v2 was built,
including the test-leakage check: [`reports/v2/V2_REPORT.md`](reports/v2/V2_REPORT.md). Full layout:
[`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

## Limitations

* STL-10 is drawn from ImageNet and the backbones are ImageNet-pretrained, so absolute accuracy may be optimistic.
* 22 STL-10 test images are near-duplicates of labelled STL-10 images (cosine similarity of at least 0.97,
  [`reports/dataset_report.json`](reports/dataset_report.json)). They stay in the official test set and affect all models.
* Open Images contains copies of some STL-10 test photos. They were removed from v2's training data; heavily
  re-cropped copies cannot be ruled out.
* v2 weak spots: vertical flip (83%), 50% occlusion (87%), JPEG quality 10 (90%).
* Rejection is not reliable for every unknown object. It was tested on 1,400 images from 19 Caltech-101 categories (v2 accepted 1,
  v1 none) and 300 noise or solid-colour images (v2 none, v1 2). Similar-looking objects, such as other animals or vehicles,
  were left out of that test.

## License

Code: [MIT](LICENSE). v1 and v2 weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They derive
from ImageNet-pretrained weights, whose terms allow only non-commercial research; no legal opinion has been obtained.
v2's extra training images come from Open Images (CC BY 2.0). The licence of the v0 weights is not determined.

## Citing

```bibtex
@software{freeknowledge2_object_recognition,
  author = {freeknowledge2},
  title  = {STL-10 Object Recognition},
  year   = {2026},
  url    = {https://github.com/freeknowledge2/Object-Recognition}
}
```

STL-10: Adam Coates, Honglak Lee, Andrew Y. Ng. *An Analysis of Single-Layer Networks in Unsupervised Feature
Learning.* AISTATS 2011.
