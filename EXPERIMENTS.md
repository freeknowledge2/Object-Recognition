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
   best_summary.json, val_report.json, data_sha256.json). Library versions are recorded per experiment batch in
   `experiments/kaggle_versions_exp_*.txt` (full `pip freeze` of the Kaggle image: `experiments/hw_benchmark/out/`).
   Checkpoints stay on Kaggle outputs.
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
| C_resnet50_scratch_160 | resnet50.yaml img 160, pretrained=false, freeze 0, lr_backbone 1e-3, no early stop | eb3537a | 0.734 [0.696–0.770] | 0.732 | 0.068 (0.046 @T) | n/a | first attempt crashed (YAML "1e-3" as string, fixed). Transfer learning is essential: −25.8 pp vs pretrained; Caltech OOD MSP AUROC 0.69 |
| C_convnext_tiny_160_seed1 | convnext.yaml img 160, seed=1 | eb3537a | 0.990 [0.980–0.998] | 0.990 | 0.094 (0.008 @T) | 0.928 | seed-variance reference |
| C_convnext_tiny_160_seed2 | convnext.yaml img 160, seed=2 | eb3537a | 0.992 [0.984–0.998] | 0.992 | 0.087 (0.008 @T) | 0.934 | seed-variance reference |
| D1_convnext_randaug | + aug.randaugment n=2 m=9 (†) | eb3537a | 0.990 [0.980–0.998] | 0.990 | 0.097 (0.013 @T) | 0.930 | within seed noise everywhere |
| D2_convnext_mixup | + aug.mixup=0.2 | eb3537a | 0.994 [0.986–1.000] | 0.994 | **0.042** (0.007 @T) | 0.932 | only change that clearly helps raw calibration: NLL 0.061 vs 0.116–0.130 (seeds) |
| D3_convnext_cutmix | + aug.cutmix=1.0 | eb3537a | 0.992 [0.984–0.998] | 0.992 | 0.068 (0.008 @T) | 0.936 | NLL 0.092; robustness at top of seed range |
| D4_convnext_erasing | + aug.random_erasing=0.25 | eb3537a | 0.992 [0.982–0.998] | 0.992 | 0.092 (0.007 @T) | 0.933 | within seed noise, incl. occlusion (0.899 vs 0.888–0.908) |
| D5_convnext_degrade | + aug.degradations blur/down/noise .25, jpeg .2 (†) = configs/convnext_degrade.yaml | eb3537a | 0.990 [0.980–0.998] | 0.990 | 0.093 (0.011 @T) | **0.937** | targeted gains outside seed range: noise 0.927 (seeds 0.884–0.905), low-res 0.927 (0.891–0.911); occlusion 0.884 slightly below |
| D5_convnext_degrade_seed1 / _seed2 | configs/convnext_degrade.yaml seed=1 / 2 | 36cd429 | 0.992 / 0.992 | 0.992 / 0.992 | 0.089 / 0.095 | 0.939 / 0.938 | D5 effect confirmed on 3 seeds |
| F_degr_mixup_s42 / s1 / s2 | convnext_degrade.yaml + aug.mixup=0.2 | 36cd429 | 0.992 / 0.992 / 0.994 | same | **0.043 / 0.056 / 0.038** | 0.938 / 0.942 / 0.945 | best raw calibration; MSP OOD unchanged |
| F_degr_cutmix_s42 / s1 / s2 | convnext_degrade.yaml + aug.cutmix=1.0 | 36cd429 | 0.994 / 0.994 / 0.992 | same | 0.076 / 0.061 / 0.066 | **0.949 / 0.947 / 0.949** | most robust (all 3 seeds above every other group) but Caltech MSP AUROC 0.985–0.988 (base 0.983–0.994), MSP FPR95 4.0% vs 2.4–3.0% |
| F_degr_mixup_erasing_s42 | + aug.mixup=0.2 aug.random_erasing=0.25 | 36cd429 | 0.994 | 0.994 | 0.041 (0.007 @T) | 0.947 | single seed: robustness ≈ cutmix, calibration ≈ mixup, occlusion 0.921 (best); seeds 1/2 in Exp G |
| E_fixmatch_convnext | configs/fixmatch_convnext.yaml (D5 recipe + FixMatch on 100k unlabelled, ssl.T 0.5, thr 0.95, 20×300 steps, bs 32/GPU) | 36cd429 | 0.992 | 0.992 | 0.061 (0.004 @T) | 0.944 | **rejected**: Caltech OOD_VAL MSP AUROC 0.898 / FPR95 13.9% (D5 seeds 0.990–0.991 / 2.3–3.4%), energy 0.857; Mahalanobis unchanged 0.999. Mask rate 0.88–0.99 |
| F_degr_mixup_erasing_s1 / s2 | + aug.mixup=0.2 aug.random_erasing=0.25 | 24fa016 | 0.990 / 0.994 | same | 0.054 / 0.044 | 0.941 / 0.945 | confirms s42 |
| G_degr_cutmix_erasing_s42 / s1 / s2 | + aug.cutmix=1.0 aug.random_erasing=0.25 | 24fa016 | 0.994 / 0.992 / 0.992 | same | 0.070 / 0.069 / 0.059 | 0.950 / 0.943 / 0.946 | MSP FPR95 4.9–6.6%: rejected |
† launched with an unspaced flow-mapping override (`{n:2,m:9}`) that YAML read as null-valued keys; the effective
values equal the code defaults shown here (the transform only checks that the mapping is non-empty). The saved
config.yaml of D1/D5 shows the malformed keys. The parser now rejects such overrides (commit 783a078).

### Findings after Experiments A/B (validation only)
- Val accuracy saturates (≥98.8% at 160/224 on 500 images): accuracy can no longer separate candidates; robustness, calibration
  and OOD are the deciding metrics from here on. Caveat: STL-10 images originate from ImageNet, so ImageNet-pretrained
  backbones may have seen them — absolute numbers can be optimistic; relative comparisons remain valid.
- Mahalanobis on penultimate features: Caltech OOD_VAL AUROC 0.996 (A/B) vs MSP 0.96–0.99; legacy recipe only 0.69 (MSP).
- Models are under-confident before scaling (T ≈ 0.46–0.64 < 1, label smoothing); temperature scaling cuts ECE to 0.01–0.02.
- 2× T4 vs 1× T4 (ResNet-50@96, 3 epochs): 925 vs 848 img/s (+9%). Training is CPU-bound (4 vCPU PIL augmentation), not GPU-bound
  (GPU-only benchmark: 2351 img/s). Further speed-ups need GPU-side augmentation / pre-resized tensors.

### Findings after Experiments C/D (validation only)
- **Seed variance** (ConvNeXt-Tiny@160, seeds 42/1/2): val acc 0.990–0.992, mean corrupted acc 0.928–0.934,
  Caltech OOD_VAL MSP AUROC 0.983–0.994, Mahalanobis 0.998–0.999, ECE@T 0.008–0.009. Any single-run difference
  inside these ranges is treated as no effect.
- No augmentation changes val accuracy beyond 1 image of 500 (val is saturated; 4–5 errors, mostly cat/deer/dog/horse).
- Effects outside seed noise: degradations → robustness to noise (+2–4 pp) and low resolution (+2–4 pp);
  MixUp → raw calibration (ECE 0.042 vs 0.087–0.094, NLL 0.061 vs 0.116–0.130; equal after temperature scaling).
  RandAugment, CutMix and RandomErasing alone: no measurable effect (single runs).
- OOD (Caltech OOD_VAL): Mahalanobis ≈ 0.998–0.999 for every pretrained ConvNeXt run; MSP/energy vary 0.98–0.997
  between seeds, so MSP is not a stable criterion for picking runs.
- Training from scratch on 4500 images: 73.4% — confirms transfer learning (plan: "transfer vs full training").
- Next (sequential, as planned): degradations + MixUp and degradations + CutMix, 3 seeds each, D5 with 2 more seeds,
  and one run with + RandomErasing; in parallel Experiment E (FixMatch, configs/fixmatch_convnext.yaml) against D5.

### Findings after Experiment F (validation only, mean ± half-range over 3 seeds)
| Recipe (ConvNeXt-Tiny@160) | Val acc | Raw ECE | Robust | Noise | Low-res | Occlusion | Caltech MSP AUROC / FPR95 |
|---|---|---|---|---|---|---|---|
| base (C) | 0.991±0.001 | 0.093±0.006 | 0.931±0.003 | 0.891±0.010 | 0.903±0.010 | 0.899±0.010 | 0.990±0.006 / 0.024 |
| + degradations (D5) | 0.991±0.001 | 0.092±0.003 | 0.938±0.001 | 0.925±0.003 | 0.932±0.005 | 0.886±0.009 | 0.990±0.000 / 0.030 |
| + degr + MixUp | 0.993±0.001 | **0.046±0.009** | 0.941±0.004 | 0.928±0.004 | 0.938±0.007 | 0.896±0.004 | 0.991±0.002 / 0.029 |
| + degr + CutMix | 0.993±0.001 | 0.068±0.007 | **0.948±0.001** | 0.932±0.004 | 0.948±0.005 | 0.910±0.005 | 0.986±0.002 / 0.040 |
- Accuracy is identical within 1 image; all recipes calibrate to ECE ≈ 0.008 after temperature scaling; Mahalanobis OOD 0.999 everywhere.
- CutMix gives the most robustness but slightly worse MSP-based OOD; under the acceptance rule it is not adopted on robustness alone.
  Exp G tests + RandomErasing on both combos (3 seeds each) before the recipe is frozen.
- Run E v1 (FixMatch) failed: rank 0 streamed the unlabelled archive inside torchrun and rank 1 hit the 600 s store timeout.
  Relaunched with a pre-download step; train.py now uses a 1 h process-group timeout (24fa016).

### Experiment E (FixMatch) — rejected under the acceptance rule
- vs. its supervised reference D5 (3 seeds): robustness 0.944 vs 0.937–0.939, raw ECE 0.061 vs 0.089–0.095, accuracy equal.
- But softmax-based OOD detection collapses: Caltech OOD_VAL MSP AUROC 0.898 (D5 0.990–0.991), FPR95 13.9% (2.3–3.4%);
  energy 0.857. The difference is far outside seed variance.
- Likely cause: the STL-10 unlabelled split contains many images outside the 10 classes; with ssl.T 0.5 sharpening the
  confidence mask passed 88–99% of them, so the model learnt to give confident class predictions to OOD content.
- Gains it brings (robustness, calibration) are matched by supervised degr + CutMix/MixUp without the OOD cost, so SSL is
  not pursued further. An OOD-filtered variant (e.g. Mahalanobis-gated pseudo-labels, ssl.T 1.0) would be the next thing to try.
- Cost: 781 s download + 3307 s training on 2× T4 (bs 32+192/GPU, 7.4 GB peak per GPU).

### Experiment G and the frozen recipe (validation only, mean ± half-range over 3 seeds)
| Recipe (ConvNeXt-Tiny@160 + degradations) | Robust | Occlusion | Raw ECE | ECE @T | Caltech MSP AUROC / FPR95 | Mahalanobis AUROC / FPR95 |
|---|---|---|---|---|---|---|
| + MixUp | 0.941±0.004 | 0.896±0.004 | 0.046±0.009 | 0.008 | 0.991 / 0.029 | 0.999 / 0.002 |
| + CutMix | 0.948±0.001 | 0.910±0.005 | 0.068±0.007 | 0.008 | 0.986 / 0.040 | 0.999 / 0.002 |
| **+ MixUp + RandomErasing** | 0.944±0.003 | **0.916±0.005** | **0.046±0.007** | 0.007 | **0.991** / 0.034 | 0.999 / 0.002 |
| + CutMix + RandomErasing | 0.946±0.004 | 0.914±0.008 | 0.066±0.006 | 0.008 | 0.984 / 0.055 | 0.999 / 0.001 |

**Decision (frozen before any test access):** recipe = ConvNeXt-Tiny@160, degradations + MixUp 0.2 + RandomErasing 0.25.
- vs. the first ConvNeXt (C, 3 seeds): robustness 0.944 vs 0.931, occlusion 0.916 vs 0.899, raw ECE 0.046 vs 0.093, accuracy equal,
  Mahalanobis OOD equal (0.999), MSP AUROC equal (0.991 vs 0.990). MSP FPR95 is ~1 pp higher (3.4% vs 2.4±0.7%); MSP is not
  the deployed OOD score, and AUROC is unchanged.
- CutMix recipes are slightly more robust but consistently worse on MSP OOD (FPR95 4–6.6%); rejected under the acceptance rule.
- Checkpoint rule fixed in advance: seed 42 of the chosen recipe (F_degr_mixup_erasing_s42), not the best-looking seed.
- Phase 6 (val + Caltech OOD_VAL only): temperature T = 0.567; abstention score = Mahalanobis (tied covariance on train
  features), threshold = 95% coverage of in-distribution val images (−3689.76): val selective accuracy 99.6%,
  Caltech OOD_VAL accepted 0.13%, synthetic OOD accepted 0.67%.

## Phase 7 — official test (one-shot, 2026-12-15 02:45–02:55 UTC) and Phase 8 release
- Test accuracy 98.88% [98.63–99.09] vs original 91.96%; corrupted-image mean 94.4% vs 68.1%; CIFAR-10 9-class 91.2% vs 33.2%;
  Caltech OOD_TEST Mahalanobis AUROC 0.999. Full table: `release/convnext_t160_v1/evaluation_report.md`.
- Release package: `release/convnext_t160_v1/` (weights on Hugging Face), CLI `release/predict.py`,
  reproduction `release/reproduce_eval.py`, tests `tests/test_release.py`, pinned `requirements-release.txt`.

## Dataset v2 — Open Images crops (branch `experiment/v2-openimages`, 2026-12-15)
**Goal:** a bigger, more varied training set for the same 10 classes, trainable well within the 30 h/week Kaggle 2× T4 quota,
compared fairly with the original model and release v1 on common test sets.

**Data (`datasets/openimages.py`, `scripts/openimages/`, manifest `datasets/splits/openimages_v1_subset.csv.gz`):**
Open Images V7 human-verified boxes → square crop (+10% context) → 192 px. Mapping: Fixed-wing aircraft→airplane,
Bird (+17 subclasses)→bird, Car (+Limousine; Van excluded)→car, Cat, Deer, Dog, Horse, Monkey, Boat (+Barge, Gondola, Canoe)→ship,
Truck. No group-of/depiction/inside boxes, box ≥12% side and ≥3% area, images with two target classes skipped, ≤2 crops/image,
≤12k crops/class. 86,883 train / 2,398 val / 4,659 test crops (test sealed like STL-10 test). Private Kaggle dataset
`johnberret/oi-stl10-crops-v1`.

**Leakage check (`python -m datasets.openimages dedup`, ResNet-50 IN1k embeddings, cosine ≥ 0.90):** Open Images contains
exact copies of STL-10 test photos (both come from Flickr; examples: `reports/v2/dedup_top_pairs_stl_test.jpg`, cosine 0.97+).
Excluded 3,677 crops (`datasets/splits/openimages_v1_exclude.json`): train/val crops close to any STL-10 test image or any OI
test crop, and OI test crops close to STL-10 train. The 0.90 threshold is conservative (it also removes look-alikes);
copies with heavy re-cropping below 0.90 cannot be ruled out. Training set after dedup: 4,500 STL-10 + 83,549 OI crops.

**Method.** N0 = the frozen v1 recipe unchanged (ConvNeXt-T@160, degradations, MixUp 0.2, RandomErasing 0.25), only the data
differs. N1 = fine-tuning recipe adapted to the bigger set, following the ConvNeXt fine-tuning recipe (Liu et al. 2022) and
LP-FT (Kumar et al. 2022): head warm-up, layer-wise LR decay 0.7 (top 2e-4), stochastic depth 0.1, weight EMA 0.9995,
square-root class-rebalanced sampling (deer/monkey ~2k crops vs 12k) with STL-10 images ×3. 12 epochs, selection on
mean(STL-10 val acc, OI val balanced acc). Throughput ~370 img/s on 2× T4 (CPU-bound as before); ~4 min/epoch.

| Run | Val acc (500) | OI val bal. acc | Robust (mean corrupted, val) | Occlusion | Raw ECE | Val NLL | Caltech MSP AUROC / FPR95 | Maha AUROC |
|---|---|---|---|---|---|---|---|---|
| v1 reference (F_degr_mixup_erasing, 3 seeds) | 0.990–0.994 | n/a | 0.941–0.947 | 0.916±0.005 | 0.046±0.007 | — | 0.991 / 0.034 | 0.999 |
| N0_oi_v1recipe | 0.988 | 0.992 | 0.947 | 0.910 | 0.035 | 0.064 | 0.981 / 0.051 | 0.9997 |
| **N1_oi_improved (s42)** | 0.992 | 0.993 | **0.951** | 0.916 | 0.037 | **0.054** | 0.981 / 0.042 | 0.9997 |
| N1_oi_improved_s1 / s2 | 0.994 / 0.992 | 0.990 / 0.992 | 0.953 / 0.953 | 0.911 / 0.920 | 0.036 / 0.034 | 0.058 / 0.054 | 0.986 / 0.036; 0.976 / 0.050 | 0.9997 / 0.9995 |

**Decision (validation only, before any test access):** N1 recipe; checkpoint = seed 42, fixed in advance
(`reports/frozen/convnext_t160_oi_v2_s42.json`, T = 0.664, Mahalanobis threshold −3800.27 at 95% val coverage).
Robustness gain over v1 holds on all 3 seeds (0.951–0.953 vs 0.941–0.947). Caveat: softmax (MSP) OOD on Caltech is slightly
worse than v1 (AUROC 0.976–0.986 vs 0.991); the deployed OOD score (Mahalanobis) is unchanged at 0.9995+.
GPU cost: N0 1.4 h, N1 1.2 h, seeds 0.8 + 0.9 h (incl. data/dedup setup), final test 0.3 h.

**Final test (one-shot, 2026-12-15 20:42–21:00 UTC, `evaluation/final_test_v2.py`, all three models on identical data):**
STL-10 test 98.95% [98.74–99.17] vs v1 98.88% vs v0 91.96% (tie with v1); Open Images test balanced acc 98.2% vs 91.6% vs 78.9%;
CIFAR-10 9-class 95.7% vs 91.2%; Caltech in-class 99.0% vs 96.6%; Imagewoof 97.4% vs 95.7%; corrupted mean 94.7% vs 94.4%;
Caltech OOD_TEST Mahalanobis AUROC 0.9994 vs 0.9991, MSP 0.983 vs 0.995. Full write-up: `reports/v2/V2_REPORT.md`.
