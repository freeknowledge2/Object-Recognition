# Experiment protocol (branch `experiment/model-rebuild`)

The original code and weights (`gui_classifier.py`, `predict_simple.py`, `best_model_STL10.pt`) are not modified.
`checkpoints/baseline_original.pt` is a byte-identical copy (same Git LFS object).

## Rules
1. **Data**: 5000 labelled STL-10 images → frozen, group-aware stratified split `datasets/splits/stl10_trainval_v1.json`
   (4500 train / 500 val, seed 42, near-duplicates kept on one side). Unlabelled 100k only for Experiment E.
2. **The official test set is sealed.** `datasets.stl10.load_split('test')` raises unless called by
   `evaluation/final_test.py` (one-shot per frozen manifest, logged to `reports/test_access_log.jsonl`) or by
   `evaluation/reproduce_baseline.py` (original model only).
3. **External sets** (CIFAR-10, Imagewoof, Caltech in-class, Caltech OOD_TEST half) are evaluated only in Phase 7.
   Caltech OOD_VAL half + synthetic images are the only OOD data used to choose the abstention threshold.
4. Every run = one config + overrides + seed + commit, stored in `experiments/<id>/` (config.yaml, history.csv,
   best_summary.json, val_report.json, data_sha256.json, versions.txt, pip_freeze.txt). Checkpoints stay on Kaggle outputs.
5. Selection metric: validation accuracy (500 images, 95% CI ≈ ±2.4 pp). Differences below ~2 pp between
   candidates are treated as ties and decided by robustness / calibration / cost, not by accuracy alone.
6. A change counts as an improvement only if it does not worsen validation robustness or calibration.

## Commands
```bash
python -m datasets.quality --data $STL                           # Phase 1 report + frozen split
python -m evaluation.reproduce_baseline --data $STL              # Phase 0: must print 0.919625
torchrun --standalone --nproc_per_node=2 -m training.hw_benchmark --data $STL
python -m training.train_ddp --config configs/resnet50.yaml --data $STL --out experiments/A_resnet50_96
python -m training.validate --run experiments/A_resnet50_96 --data $STL --ext $EXT
python -m evaluation.final_test --manifest reports/frozen/<id>.json --data $STL --ext $EXT   # once, at the end
python kaggle/job.py --name <slug> --commit <sha> --cmd "<command>"                          # run on Kaggle 2x T4
pytest -q tests
```

## Registry
| ID | Config / overrides | Commit | Val acc | Val macro-F1 | Val ECE | Robust (mean corrupted) | Notes |
|---|---|---|---|---|---|---|---|
