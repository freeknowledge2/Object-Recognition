# Model card — STL-10 classifier v1 (ConvNeXt-Tiny @160)

**Task:** 10-class image classification (airplane, bird, car, cat, deer, dog, horse, monkey, ship, truck) with abstention
("unknown") for images that do not look like any of these classes.

**Architecture:** torchvision ConvNeXt-Tiny (ImageNet-1k pretrained), linear head, 27.8 M parameters, input 160×160.

**Training data:** 4500 labelled STL-10 train images (frozen group-aware split, 500 held out for validation).
No test images, no unlabelled images. Recipe: AdamW (backbone 5e-5, head 1e-3, wd 0.05), 2-epoch head warm-up,
cosine schedule, label smoothing 0.1, AMP fp16, DDP on 2× T4; augmentation = RandomResizedCrop + flip + colour jitter +
synthetic degradations (blur, down-sampling, noise, JPEG) + MixUp 0.2 + RandomErasing 0.25; early stop on val accuracy.

**Preprocessing:** RGB → resize shorter side to 160 (bicubic) → centre crop 160 → ImageNet mean/std (`preprocessing.json`).

**Outputs:** temperature-calibrated probabilities (T = 0.567, fitted on val) and an abstain flag
(Mahalanobis distance on penultimate features vs. class means from the training set; threshold keeps 95% of val images).

**Headline results (official test, measured once):** accuracy 98.88% [98.63–99.09] vs 91.96% for the original model;
mean accuracy on corrupted images 94.4% vs 68.1%; CIFAR-10 (9 classes) 91.2% vs 33.2%; Caltech OOD AUROC 0.999.
Details: `evaluation_report.md`.

**Intended use:** classifying photos of the 10 STL-10 categories; research and teaching. Not for safety-critical decisions.

**Known limitations:** possible overlap between STL-10 and the ImageNet pretraining data; ~5% of valid images are
rejected at the chosen operating point; weaker on upside-down images and heavy occlusion; classes outside the 10 are
rejected rather than recognised.

**Files:** `best_model.pt` (weights only, distributed separately), `model_config.yaml`, `class_mapping.json`,
`preprocessing.json`, `ood_stats.npz`, `training_config.yaml`, `training_history.csv`.
Inference: `python -m release.predict --model-dir <dir> image.jpg`. Reproduction: `python -m release.reproduce_eval`.
