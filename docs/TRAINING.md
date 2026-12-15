# Training and evaluation guide

This guide covers the reproducible pipeline used to build the v1 model (ConvNeXt-Tiny @160). The original v0 model was
trained in Google Colab with a script that is not part of this repository; its recipe is reproduced, with validation-based
selection, by [`configs/baseline.yaml`](../configs/baseline.yaml).

## Contents

1. [Setup](#setup)
2. [Data](#data)
3. [Configurations](#configurations)
4. [Training](#training)
5. [Validation report](#validation-report)
6. [Experiment rules](#experiment-rules)
7. [Final test (one shot)](#final-test-one-shot)
8. [Building a release package](#building-a-release-package)
9. [Running on Kaggle](#running-on-kaggle)
10. [Troubleshooting](#troubleshooting)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt     # version ranges for training
# or: pip install -r requirements-release.txt   (exact versions used for the release build and tests)
```

Hardware used for v1: 2× NVIDIA T4 (16 GB) on Kaggle, about 7 minutes per run and 2.5 GB peak memory per GPU.
The code also runs on one GPU or on CPU (slowly). Exact library versions of every run are stored in
`experiments/kaggle_versions_*.txt` and `experiments/hw_benchmark/out/`.

## Data

`--data` is a directory that holds the extracted STL-10 binaries (`train_X.bin`, `train_y.bin`, `test_X.bin`,
`test_y.bin`, optionally `unlabeled_X.bin`). If they are missing, training streams the official archive
(<https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz>, about 2.6 GB) and keeps only the needed files.
SHA-256 hashes are checked against [`datasets/stl10.py`](../datasets/stl10.py) and written to each run's
`data_sha256.json`.

- **Train / validation:** the 5000 labelled images are split by the committed, frozen file
  [`datasets/splits/stl10_trainval_v1.json`](../datasets/splits/stl10_trainval_v1.json): 4500 train, 500 validation,
  stratified, seed 42, near-duplicate groups kept on one side. `python -m datasets.quality --data $STL10` regenerates
  the QC report and refuses to overwrite the split.
- **Test:** sealed. `datasets.stl10.load_split(root, "test")` raises `PermissionError` unless the caller passes
  `allow_test=True`, which only [`evaluation/final_test.py`](../evaluation/final_test.py),
  [`evaluation/reproduce_baseline.py`](../evaluation/reproduce_baseline.py) and `release/reproduce_eval.py --test` do.
  This is a code convention, not access control: do not bypass it for model selection.
- **External sets** (CIFAR-10, Caltech-101, Imagewoof) are downloaded on demand by
  [`datasets/external.py`](../datasets/external.py) into the `--ext` directory. They are never used for training.
  Only the Caltech OOD_VAL half and synthetic images may be used to choose the abstention threshold.

## Configurations

Configs live in [`configs/`](../configs/) and may inherit from another file with `base:`.

| File | Purpose |
|---|---|
| `baseline.yaml` | original v0 recipe (ResNet-50, MLP head, 96 px, STL-10 normalisation), selected on validation |
| `resnet50.yaml` | new pipeline: ResNet-50, linear head, discriminative LR, warm-up, early stopping |
| `efficientnet.yaml` | EfficientNetV2-S variant |
| `convnext.yaml` | ConvNeXt-Tiny variant |
| `convnext_degrade.yaml` | ConvNeXt-Tiny @160 + synthetic degradations (blur, down-sampling, noise, JPEG) |
| `semi_supervised.yaml`, `fixmatch_convnext.yaml` | FixMatch on the unlabelled split (rejected, see `EXPERIMENTS.md`) |

Override any key from the command line with `--set key.sub=value` (several allowed). Values are parsed as YAML.
Flow mappings need spaces after colons, e.g. `--set "aug.randaugment={n: 2, m: 9}"`; malformed mappings are rejected.

## Training

```bash
# v1 recipe on all visible GPUs (one process per GPU via torchrun)
python -m training.train_ddp --config configs/convnext_degrade.yaml --data $STL10 \
    --set aug.mixup=0.2 aug.random_erasing=0.25 seed=42 --out runs/v1_repro

# single process (CPU or one GPU)
python -m training.train --config configs/resnet50.yaml --data $STL10 --out runs/resnet50

# resume: re-running with the same --out continues from <out>/last.pt automatically (or pass --resume <checkpoint>)
python -m training.train --config configs/resnet50.yaml --data $STL10 --out runs/resnet50
```

`batch_per_gpu` is per process; v1 used 2 GPUs × 64. A different GPU count changes the effective batch size.

Each run directory contains `config.yaml` (resolved config), `data_sha256.json`, `history.csv`, `best_summary.json`
and the checkpoints `best.pt` / `last.pt`. Checkpoints are git-ignored (`experiments/**/*.pt`) and must not be committed.

Phase 4 hardware check (device memory, DDP gradient sync, data-loader throughput):

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m training.hw_benchmark --data $STL10
```

## Validation report

```bash
python -m training.validate --run runs/v1_repro --data $STL10 --ext $EXT
```

Writes `val_report.json` (accuracy, macro-F1, calibration with a temperature fitted on validation, robustness on corrupted
validation copies, OOD on synthetic images and Caltech OOD_VAL, latency) and a reliability diagram. It never reads the
test set. Use `--no-robust` to skip the robustness sweep.

## Experiment rules

The protocol and the registry of all runs are in [`EXPERIMENTS.md`](../EXPERIMENTS.md). In short:

1. One run = one config + overrides + seed + commit, recorded in `experiments/<id>/`.
2. Validation accuracy on 500 images has a 95% CI of about ±1–2 pp; smaller differences are ties, decided by
   robustness, calibration, OOD detection and cost over several seeds.
3. A change counts as an improvement only if it does not worsen robustness or calibration.

## Final test (one shot)

When all experiments are finished, write a manifest in `reports/frozen/<id>.json` (checkpoint SHA-256, config,
temperature, OOD score and threshold), commit it, then run once:

```bash
python -m evaluation.final_test --manifest reports/frozen/<id>.json --data $STL10 --ext $EXT
```

The script refuses a checkpoint whose hash differs from the manifest, refuses a second run for the same manifest id,
logs every access to `reports/test_access_log.jsonl`, and evaluates the original model on the same images for comparison.
Never use its output to pick between models.

To check that the evaluation code reproduces the original model's known number (0.919625):

```bash
python -m evaluation.reproduce_baseline --data $STL10
```

## Building a release package

```bash
python -m release.build_release --manifest reports/frozen/<id>.json --ckpt <run>/best.pt --data $STL10 --out <dir>
python -m release.reproduce_eval --model-dir <dir> --data $STL10            # validation-side check, no test access
```

`build_release` verifies the checkpoint hash against the manifest, exports weights only (`best_model.pt`), fits the
Mahalanobis statistics on the 4500 training images and checks that the validation accuracy and threshold recorded at
freeze time are reproduced (`release_check.json`).

## Running on Kaggle

[`kaggle/job.py`](../kaggle/job.py) packs the repository at an exact commit into a private Kaggle script kernel
(2× T4) and runs the given commands; results land in the kernel output.

```bash
python kaggle/job.py --user <kaggle-username> --name <slug> --commit <sha> \
    --cmd "python -m training.train_ddp --config configs/convnext_degrade.yaml --data /kaggle/temp/stl10 --out /kaggle/working/out/run"
kaggle kernels status <kaggle-username>/or-<slug>
kaggle kernels output <kaggle-username>/or-<slug> -p <dir>
```

It needs the Kaggle CLI and your own API token in `~/.kaggle/`. Never commit a token. The Kaggle account is
required: pass `--user <kaggle-username>` or set `KAGGLE_USERNAME`; there is no default.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `UnpicklingError` / `invalid load key 'v'` when loading `best_model_STL10.pt` | The file is a Git LFS pointer: run `git lfs install && git lfs pull`. |
| `PermissionError: Official STL-10 test is sealed` | Expected. Use the validation split; only the final-test scripts may read the test set. |
| CUDA out of memory | Lower `train.batch_per_gpu` (and note that the effective batch size changes). |
| Low GPU utilisation | CPU augmentation is the bottleneck (2 GPUs gave only +9% over 1); raise `train.workers` if CPUs allow. |
| DDP timeout while rank 0 downloads the unlabelled split | Download the data before launching, or keep the 1 h process-group timeout. |
