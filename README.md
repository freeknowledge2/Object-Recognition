# STL-10 Object Recognition

An image classifier for the ten [STL-10](https://ai.stanford.edu/~acoates/stl10/) classes: airplane, bird, car, cat,
deer, dog, horse, monkey, ship and truck. It returns calibrated probabilities and says "unknown" when an image belongs to
none of them.

The current model is **v2**: ConvNeXt-Tiny at 160×160, trained on STL-10 and 83,549 Open Images crops. Its weights are
in this repository.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="reports/figures/01_headline_accuracy-dark.png">
  <img alt="Accuracy of v0, v1 and v2 on STL-10 and four other test sets" src="reports/figures/01_headline_accuracy.png" width="100%">
</picture>

## Quick start

You need Python 3 (tested with 3.13) and [Git LFS](https://git-lfs.com/). A GPU is optional.

```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
git lfs install
git lfs pull --include "release/convnext_t160_v2/*"   # v2 weights, 111 MB

python -m venv .venv
source .venv/bin/activate                              # Windows: .venv\Scripts\activate
pip install -r requirements-release.txt
```

Classify images:

```bash
python -m release.predict --model-dir release/convnext_t160_v2 photo.jpg other.png
# photo.jpg: dog  p=0.999  (top class: dog, ood_score=-1813.4)
```

Or from Python:

```python
from PIL import Image
from release.predict import Predictor

model = Predictor("release/convnext_t160_v2")         # device="cuda" for a GPU
result = model([Image.open("photo.jpg")])[0]
result["class"], result["probability"], result["abstain"]
```

`probability` is temperature-calibrated. `abstain: True` means the image does not look like any of the ten classes and
should be treated as "unknown"; about 4% of genuine STL-10 images are also rejected at this threshold. Add `--json` to
the command for machine-readable output. Full reference: [`docs/API.md`](docs/API.md).

### Test models in the browser: AI Lab

![AI Lab comparing v2, v1 and v0 on one image](docs/ai-lab/2-result.png)

`webapp/` (AI Lab) is a local web page that replaces the old Tkinter GUI (`gui_classifier.py`). Drop in images, pick one or more
models (v2, v1, the original v0) and compare their answers side by side. A robustness chart shows how each model's
accuracy falls as the images get blurrier, noisier, smaller, more compressed, darker or partly covered, and the
results export as CSV or JSON.

```bash
pip install -r webapp/requirements.txt
python -m webapp                                        # then open http://127.0.0.1:8000
```

The server only listens on your own machine and images never leave it. Models whose weights are missing are listed
with the command that installs them (v1 weights are on Hugging Face, v0 needs `git lfs pull --include=best_model_STL10.pt`).
A walkthrough with screenshots and a short video is in [`docs/AI_LAB.md`](docs/AI_LAB.md).

If loading fails with an unpickling error, `best_model.pt` is still a Git LFS pointer: run `git lfs pull`.

## Models

| | v0 (original) | v1 | **v2 (current)** |
|---|---|---|---|
| Network | ResNet-50 @96 | ConvNeXt-Tiny @160 | ConvNeXt-Tiny @160 |
| Training data | STL-10 | STL-10 | STL-10 + Open Images |
| STL-10 test (8000 images) | 91.96% | 98.88% | 98.95% |
| Corrupted test images, mean of 25 | 68.1% | 94.4% | 94.7% |
| CIFAR-10, 9 shared classes | 33.2% | 91.2% | 95.7% |
| Caltech-101, shared classes | 82.3% | 96.6% | 99.0% |
| "Unknown" detection, AUROC | none | 0.999 | 0.999 |
| Weights | `best_model_STL10.pt` (LFS) | [Hugging Face](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) | [`release/convnext_t160_v2/`](release/convnext_t160_v2/) (LFS) |

All three were scored once, by the same code, on the same images
([`reports/final_test_v2_convnext_t160_oi_v2_s42.json`](reports/final_test_v2_convnext_t160_oi_v2_s42.json)).
On STL-10, v1 and v2 are tied (84 vs 90 errors, overlapping confidence intervals). v2's gain is on photos that do not
come from STL-10, which is what most real inputs look like.

More detail:

- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): per-class results, robustness by corruption, OOD metrics
- [`docs/FIGURES.md`](docs/FIGURES.md): all comparison charts
- [`reports/v2/V2_REPORT.md`](reports/v2/V2_REPORT.md): how v2 was built, including the test-leakage check
- [v2 model card](release/convnext_t160_v2/model_card.md) and [v1 model card](release/convnext_t160_v1/model_card.md)

<details>
<summary>Weight files and checksums</summary>

| File | Model | Size | SHA-256 |
|---|---|---|---|
| `release/convnext_t160_v2/best_model.pt` | v2 | 111,379,527 B | `90b354d4314746fdda6cff3055c03977e3107ee5d98aafaa756230ab0e4d4f13` |
| `best_model.pt` on Hugging Face | v1 | 111,379,527 B | `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe` |
| `best_model_STL10.pt`, `checkpoints/baseline_original.pt` | v0 | 296,798,132 B | `f49f4304…aa76db21` |

To use v1, download it into its package directory:
`huggingface-cli download jd73ydjia/stl10-convnext-tiny-160 best_model.pt --local-dir release/convnext_t160_v1`.
The original v0 model runs with `python predict_simple.py photo.jpg` (it has no "unknown" output).

</details>

## Training and evaluation

Training recipes, the data split and the evaluation protocol are in [`docs/TRAINING.md`](docs/TRAINING.md). v1's
training code is on `main`; v2's Open Images pipeline is on
[`experiment/v2-openimages`](https://github.com/freeknowledge2/Object-Recognition/tree/experiment/v2-openimages).
The official STL-10 test set is sealed in code and was used once per frozen model
([`reports/test_access_log.jsonl`](reports/test_access_log.jsonl)). Every experiment is logged in
[`EXPERIMENTS.md`](EXPERIMENTS.md).

```
configs/      training configurations       evaluation/   metrics, calibration, OOD, robustness, final test
datasets/     data loading, split, QC       release/      model packages, inference CLI and API
models/       model factory                 reports/      audits, frozen manifests, test results, figures
training/     training and validation       tests/        pytest suite
```

Run the tests with `pytest -q tests`. Tests that need the dataset or weights skip and say why.
Layout details: [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md).

## Limitations

- STL-10 comes from ImageNet and the backbone is ImageNet-pretrained, so absolute accuracy may be optimistic.
- Open Images contains copies of some STL-10 test photos. They were removed from v2's training data, but heavily
  re-cropped copies cannot be ruled out.
- Weak spots of v2: vertically flipped images (83%), half the object hidden (87%), heavy JPEG compression (90%).
- Objects outside the ten classes are rejected, not recognised.

## Licence

Code: [MIT](LICENSE). v1 and v2 weights: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial
use with attribution. They derive from ImageNet-pretrained weights, and ImageNet's terms allow only non-commercial
research; no legal opinion has been obtained, so the non-commercial licence is the conservative choice. v2's extra
training images come from Open Images (CC BY 2.0, per-image authors in the Open Images metadata). The licence of the v0
weights is not determined.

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

Questions and bug reports: [GitHub issues](https://github.com/freeknowledge2/Object-Recognition/issues).
Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md). Security: [`SECURITY.md`](SECURITY.md).
