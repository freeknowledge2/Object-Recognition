# Python API

Run all examples from the repository root (the packages `datasets`, `models`, `training`, `evaluation` and `release`
are imported from there). Classes are always in this order:

```python
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]   # datasets.stl10.CLASSES
```

## Contents

- [Models v1 and v2: `release.predict.Predictor`](#models-v1-and-v2-releasepredictpredictor)
- [Original model v0: `models.legacy.SmartModel`](#original-model-v0-modelslegacysmartmodel)
- [Model factory: `models.factory`](#model-factory-modelsfactory)
- [Data: `datasets.stl10`](#data-datasetsstl10)
- [Metrics: `evaluation`](#metrics-evaluation)

## Models v1 and v2: `release.predict.Predictor`

Needs a release directory with `best_model.pt`. For v2 that is [`release/convnext_t160_v2/`](../release/convnext_t160_v2/)
after `git lfs pull`. For v1, add `best_model.pt` from
Hugging Face ([`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)) to
[`release/convnext_t160_v1/`](../release/convnext_t160_v1/). Both have the same interface and output format.

```python
from PIL import Image
from release.predict import Predictor

predictor = Predictor("path/to/convnext_t160_v1", device="cpu")   # or "cuda"
results = predictor([Image.open("a.jpg"), Image.open("b.png")])
```

`Predictor(model_dir, device="cpu")` reads `model_config.yaml`, `class_mapping.json` and `ood_stats.npz`, and loads
`best_model.pt` with `torch.load(..., weights_only=True)`.

Calling it with a list of PIL images returns one dict per image:

| Key | Type | Meaning |
|---|---|---|
| `class` | `str` | most likely class |
| `probability` | `float` | temperature-calibrated probability of `class` (T = 0.567) |
| `probs` | `dict[str, float]` | calibrated probabilities of all ten classes (sum to 1) |
| `ood_score` | `float` | negative minimum Mahalanobis distance of the penultimate features to the class means (higher = more typical) |
| `abstain` | `bool` | `True` when `ood_score` is below the frozen threshold: treat the image as "unknown" |

Preprocessing is applied inside: RGB conversion, resize of the shorter side to 160 (bicubic), centre crop 160,
ImageNet mean/std ([`preprocessing.json`](../release/convnext_t160_v1/preprocessing.json)). Results are deterministic
for the same input.

At the frozen threshold about 95% of genuine STL-10 images are answered (accuracy 99.55% on those) and almost all
unrelated images are rejected. To use another operating point, choose a new threshold on validation data, not on test data.

`Predictor` does not check the SHA-256 of `best_model.pt`. Compare it yourself with `weights_sha256` in
`model_config.yaml`:

```bash
sha256sum path/to/convnext_t160_v1/best_model.pt
```

Command line: `python -m release.predict --model-dir <dir> image1.jpg [image2.png ...] [--json] [--device cpu]`.

## Original model v0: `models.legacy.SmartModel`

The original architecture (ResNet-50 backbone and an MLP head), unchanged, for loading `best_model_STL10.pt` or its
copy `checkpoints/baseline_original.pt` (fetch them first with `git lfs pull`).

```python
import torch
from PIL import Image
from torchvision import transforms
from models.legacy import SmartModel, LEGACY_PREPROCESS
from datasets.stl10 import CLASSES

ckpt = torch.load("best_model_STL10.pt", map_location="cpu", weights_only=False)
model = SmartModel()
model.load_state_dict(ckpt["model"])
model.eval()

tf = transforms.Compose([
    transforms.Resize((96, 96)),                       # squash: aspect ratio is not kept
    transforms.ToTensor(),
    transforms.Normalize(LEGACY_PREPROCESS["mean"], LEGACY_PREPROCESS["std"]),
])
with torch.no_grad():
    probs = model(tf(Image.open("a.jpg").convert("RGB")).unsqueeze(0)).softmax(1)[0]
top3 = probs.topk(3)
print([(CLASSES[i], round(float(p), 3)) for p, i in zip(top3.values, top3.indices)])
```

The checkpoint is a dict with keys `epoch`, `model`, `optimizer`, `test_acc`, `train_acc`, `history`.
Use `weights_only=False` only for files from this repository: it allows arbitrary code execution for untrusted files.

v0 has no "unknown" output and its probabilities are not calibrated. Random noise images, for example, are classified
as "cat" with high confidence.

## Model factory: `models.factory`

```python
from models.factory import Classifier, build_model, IMAGENET_MEAN, IMAGENET_STD

m = Classifier("convnext_tiny", head="linear", pretrained=False)   # also "resnet50", "efficientnet_v2_s"; head "mlp"
logits = m(x)            # (N, 10)
feats = m.features(x)    # (N, m.feat_dim), penultimate features used for Mahalanobis OOD
m = build_model({"model": {"arch": "convnext_tiny", "head": "linear", "pretrained": False, "dropout": 0.2}})
```

`pretrained=True` downloads torchvision ImageNet weights (ResNet-50 `IMAGENET1K_V2`, EfficientNetV2-S and
ConvNeXt-Tiny `IMAGENET1K_V1`).

## Data: `datasets.stl10`

```python
from datasets import stl10

stl10.download("/data/stl10")                 # streams the official archive, keeps the needed files
stl10.verify("/data/stl10")                   # {file: sha256}; compare with stl10.SHA256
X, y = stl10.load_split("/data/stl10", "train")   # "train" (4500), "val" (500), "trainval", "unlabeled"
split = stl10.load_frozen_split()             # indices of the committed train/val split
stl10.load_split("/data/stl10", "test")       # raises PermissionError: the test set is sealed
```

## Metrics: `evaluation`

| Module | Contents |
|---|---|
| `evaluation.classification` | accuracy with bootstrap CI, macro-F1, top-3, per-class metrics, confusion matrix |
| `evaluation.calibration` | temperature fitting, ECE, NLL, Brier, reliability diagram |
| `evaluation.ood` | MSP, energy and Mahalanobis scores, AUROC, FPR at 95% TPR |
| `evaluation.robustness` | corrupted copies (blur, noise, occlusion, low resolution, geometry, lighting) |
| `evaluation.final_test` | one-shot evaluation on the official test set (see [`TRAINING.md`](TRAINING.md#final-test-one-shot)) |
