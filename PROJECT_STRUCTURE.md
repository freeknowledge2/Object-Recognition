# Project structure

```
Object-Recognition/
├── README.md                     overview, quick start, results
├── EXPERIMENTS.md                experiment protocol and registry of every run (validation only)
├── CHANGELOG.md                  release history
├── CONTRIBUTING.md               how to contribute
├── SECURITY.md                   how to report security issues
├── PROJECT_STATUS.md             current status and open decisions
├── GIT_SETUP.md                  Git and Git LFS notes for this repository
├── LICENSE                       MIT (code only; see README for the weights)
├── requirements.txt              dependencies of the original GUI / CLI
├── requirements-train.txt        dependency ranges for the training pipeline
├── requirements-release.txt      exact versions used for the v1 release build and the tests
├── .gitattributes                LF line endings; *.pt and *.pth stored with Git LFS
├── .gitignore                    excludes datasets, run outputs and new checkpoints
│
├── predict_simple.py             original model (v0): classify one image from the command line
├── gui_classifier.py             original model (v0): Tkinter desktop GUI
├── test_gui.py                   checks Tkinter, Pillow and PyTorch imports, then starts the GUI (manual script, not pytest)
├── best_model_STL10.pt           original v0 weights (Git LFS, ~297 MB)
├── checkpoints/
│   └── baseline_original.pt      byte-identical copy of best_model_STL10.pt (same LFS object) used by the pipeline
│
├── configs/                      YAML training configs (`base:` inheritance, `--set` overrides)
├── datasets/
│   ├── stl10.py                  download, SHA-256 verification, loaders, sealed test split
│   ├── splits/stl10_trainval_v1.json   frozen 4500/500 train/validation split
│   ├── splits/openimages_v1_*    v2: list of Open Images crops, near-duplicate exclusion list
│   ├── openimages.py             v2: Open Images crop loader (sealed test split) and near-duplicate scan
│   ├── transforms.py             train / eval transforms, synthetic degradations
│   ├── loaders.py                in-memory and file-based datasets
│   ├── quality.py                data QC report and split generation
│   └── external.py               CIFAR-10, Caltech-101, Imagewoof (evaluation only)
├── models/
│   ├── factory.py                ResNet-50 / EfficientNetV2-S / ConvNeXt-Tiny classifiers
│   └── legacy.py                 the original SmartModel, unchanged
├── training/
│   ├── train.py                  training entry point (CPU, 1 GPU, DDP)
│   ├── train_ddp.py              torchrun launcher on all visible GPUs
│   ├── validate.py               validation report (classification, calibration, robustness, OOD, latency)
│   ├── checkpoint.py             atomic checkpoint save / load (with RNG state and git commit), weights export
│   └── hw_benchmark.py           multi-GPU hardware check
├── evaluation/
│   ├── classification.py, calibration.py, ood.py, robustness.py   metrics
│   ├── final_test.py             one-shot official test evaluation from a frozen manifest
│   └── reproduce_baseline.py     re-evaluates the original model (must give 0.919625)
├── release/
│   ├── convnext_t160_v1/         v1 package WITHOUT weights: config, preprocessing, class mapping,
│   │                             OOD statistics, model card, evaluation report, training history
│   ├── convnext_t160_oi_v2/      v2 package WITHOUT weights (same layout)
│   ├── predict.py                v1 inference CLI and `Predictor` API
│   ├── build_release.py          builds the package from the frozen manifest
│   └── reproduce_eval.py         re-checks released numbers
├── experiments/
│   ├── <run id>/                 config.yaml, history.csv, best_summary.json, val_report.json, data_sha256.json
│   ├── kaggle_commit_exp_*.txt   commit each experiment batch ran at
│   ├── kaggle_versions_exp_*.txt torch / torchvision versions and GPU count per batch
│   └── hw_benchmark/out/         hardware benchmark output incl. full pip freeze of the Kaggle image
├── reports/                      audits, frozen manifest, final test results, test access log (see reports/README.md)
├── kaggle/job.py                 runs commands on Kaggle 2× T4 at an exact commit
├── kaggle/v2_run.sh, v2_final_test.sh   v2 training run and one-shot three-model test
├── scripts/openimages/           builds the Open Images crop dataset from the official annotations
├── tests/                        pytest suite (test_pipeline.py, test_release.py)
├── docs/
│   ├── TRAINING.md               training and evaluation guide
│   ├── API.md                    Python API
│   └── BENCHMARKS.md             measured results
└── .github/                      issue and pull request templates
```

Not in the repository (git-ignored or external): datasets, run directories, training checkpoints
(`experiments/**/*.pt`, `checkpoints/*.pt` except the baseline copy) and the v1 weights
(`release/convnext_t160_v1/best_model.pt`).
