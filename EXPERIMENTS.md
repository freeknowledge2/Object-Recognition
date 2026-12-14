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
| A0_legacy_recipe_96 | baseline.yaml (original recipe, val-selected) | bbb28e3+5a90148 | 0.912 [0.886–0.934] | 0.911 | 0.060 (0.037 @T) | 0.680 | consistent with original test 0.920 → val split is a sane proxy |
| A_resnet50_96 | resnet50.yaml | 5a90148 | 0.968 [0.950–0.982] | 0.968 | 0.087 (0.020 @T) | 0.846 | new pipeline at same resolution: +5.6 pp val, robustness +17 pp |
| B_resnet50_160 | resnet50.yaml data.img_size=160 | 5a90148 | 0.988 [0.976–0.996] | 0.988 | 0.099 (0.013 @T) | **0.878** | best robustness; chosen resolution |
| B_resnet50_224 | resnet50.yaml data.img_size=224 | 5a90148 | 0.992 [0.984–0.998] | 0.992 | 0.101 (0.010 @T) | 0.842 | ≈160 on accuracy (CI overlap), worse low-res/noise, 1.7× slower |
| C_convnext_tiny_160 | convnext.yaml data.img_size=160 | b3a8b18 | **0.992** [0.982–0.998] | 0.992 | 0.099 (0.009 @T) | **0.931** | winner: +5.3 pp robustness vs ResNet-50@160, best OOD (MSP 0.993 / Maha 0.998) |
| C_effnetv2s_160 | efficientnet.yaml data.img_size=160 | b3a8b18 | 0.990 [0.980–0.998] | 0.990 | 0.101 (0.009 @T) | 0.906 | 3× slower bs1 latency (19 ms) |
| C_resnet50_mlphead_160 | resnet50.yaml img 160, model.head=mlp | b3a8b18 | 0.986 [0.974–0.996] | 0.986 | 0.107 (0.011 @T) | 0.870 | improved head brings nothing over linear head |
| C_resnet50_nofreeze_160 | resnet50.yaml img 160, freeze_epochs=0 | b3a8b18 | 0.988 [0.976–0.996] | 0.988 | 0.105 (0.009 @T) | n/a | head warm-up (freeze) makes no measurable difference |
| C_resnet50_scratch_160 | pretrained=false | b3a8b18 | — | — | — | — | crashed (YAML "1e-3" parsed as string; fixed), rerun in D batch |

### Findings after Experiments A/B (validation only)
- Val accuracy saturates (≥98.8% at 160/224 on 500 images): accuracy can no longer separate candidates; robustness, calibration
  and OOD are the deciding metrics from here on. Caveat: STL-10 images originate from ImageNet, so ImageNet-pretrained
  backbones may have seen them — absolute numbers can be optimistic; relative comparisons remain valid.
- Mahalanobis on penultimate features: Caltech OOD_VAL AUROC 0.996 (A/B) vs MSP 0.96–0.99; legacy recipe only 0.69 (MSP).
- Models are under-confident before scaling (T ≈ 0.46–0.64 < 1, label smoothing); temperature scaling cuts ECE to 0.01–0.02.
- 2× T4 vs 1× T4 (ResNet-50@96, 3 epochs): 925 vs 848 img/s (+9%). Training is CPU-bound (4 vCPU PIL augmentation), not GPU-bound
  (GPU-only benchmark: 2351 img/s). Further speed-ups need GPU-side augmentation / pre-resized tensors.
