# Model card — STL-10 classifier v1 (ConvNeXt-Tiny @160)

**Model card date:** 2026-12-15
**Project contact:** GitHub repository https://github.com/freeknowledge2/Object-Recognition (maintainer: freeknowledge2);
questions and issues via GitHub issues. No other contact has been specified.

**Task:** 10-class image classification (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck) with abstention
("unknown") for images that do not look like any of these classes.

**Architecture:** torchvision ConvNeXt-Tiny (ImageNet-1k pretrained), linear head, 27.8 M parameters, input 160×160.

**Training data:** 4500 labelled STL-10 train images (frozen group-aware split, 500 held out for validation).
No test images, no unlabelled images. Recipe: AdamW (backbone 5e-5, head 1e-3, wd 0.05), 2-epoch head warm-up,
cosine schedule, label smoothing 0.1, AMP fp16, DDP on 2× T4; augmentation = RandomResizedCrop + flip + colour jitter +
synthetic degradations (blur, down-sampling, noise, JPEG) + MixUp 0.2 + RandomErasing 0.25; early stop on val accuracy.

**Preprocessing:** RGB → resize shorter side to 160 (bicubic) → centre crop 160 → ImageNet mean/std (`preprocessing.json`).

**Outputs:** temperature-scaled probabilities (T = 0.567, fitted on val) and an abstain flag
(negative squared Mahalanobis distance of the penultimate features to the nearest training class mean; abstains below a
threshold that keeps 95% of val images).

**Headline results (official test; scored twice on 2026-12-15 with the same confusion matrix):** accuracy 98.88% [98.63–99.09] vs 91.96% for the original model;
mean accuracy on corrupted images 94.4% vs 68.1%; CIFAR-10 (9 classes) 91.2% vs 33.2%; Caltech OOD AUROC 0.999.
Details: `evaluation_report.md`.

**Intended use:** classifying photos of the 10 STL-10 categories; research and teaching. Not for safety-critical decisions.

**Known limitations:** possible overlap between STL-10 and the ImageNet pretraining data; ~5% of valid images are
rejected at the chosen operating point; weaker on upside-down images and heavy occlusion; objects outside the 10
classes are often, but not always, rejected; near-class objects (other animals, vehicles) were not tested.

## Weight provenance
- **Initialisation:** torchvision `convnext_tiny` with `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` (ImageNet-1k acc@1 82.52 per the
  torchvision documentation: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html).
  These weights were trained by the torchvision team on ImageNet-1k (ILSVRC-2012).
- **Fine-tuning:** all layers fine-tuned on 4500 labelled STL-10 images (recipe above). STL-10 images were themselves
  "acquired from labeled examples on ImageNet" (https://ai.stanford.edu/~acoates/stl10/).
- **Released artefact:** `best_model.pt` = `state_dict` of the fine-tuned model, SHA-256 in `model_config.yaml`
  (`3b4af95e…`); full training checkpoint SHA-256 `eac2baa6…` in `reports/frozen/convnext_t160_degr_mixup_re_s42_v1.json`.

## Licence and terms
These items are kept separate on purpose; none of them settles the others.
1. **This repository's code:** MIT License (`LICENSE`).
2. **ImageNet (data used to train the initial weights and the source of STL-10 images):** access is granted by
   https://image-net.org/download under terms that allow use "only for non-commercial research and educational purposes";
   the terms bind the researcher (and their employer, for a for-profit company) and come with no warranties.
3. **STL-10 dataset:** obtained from https://ai.stanford.edu/~acoates/stl10/; that page states its image source (ImageNet)
   but this project has not identified a separate licence for STL-10.
4. **torchvision pretrained weights:** the model documentation page linked above does not state a licence for the weights;
   the torchvision code is BSD-licensed (package metadata `License: BSD`), which is not by itself a statement about the weights.
5. **The fine-tuned weights in this release:** released by the maintainer under
   [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial, attribution required), decided
   2026-12-15. This is a conservative choice given items 2–4; no legal opinion has been obtained on whether the dataset
   terms carry over to trained weights. The licence covers this project's contribution only and does not grant rights
   that the upstream terms (ImageNet, STL-10, torchvision) do not.

**Distribution:** Hugging Face
([`jd73ydjia/stl10-convnext-tiny-160`](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160)). SHA-256 of `best_model.pt`: `3b4af95e8e31320233683d6bf51c42ac5351fe267cf2aa7a3048a78797e30fbe`.

**Files:** `best_model.pt` (weights only, on Hugging Face, not in git), `model_config.yaml`, `class_mapping.json`,
`preprocessing.json`, `ood_stats.npz`, `training_config.yaml`, `training_history.csv`.
Inference: `python -m release.predict --model-dir <dir> image.jpg`. Reproduction: `python -m release.reproduce_eval`.
