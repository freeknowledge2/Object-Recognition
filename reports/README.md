# Reports

| File | What it is | Language |
|---|---|---|
| [`MODEL_AUDIT_REPORT.md`](MODEL_AUDIT_REPORT.md) | Independent audit of the original model (v0) at commit `3a1b38d`, 2026-12-14 | Polish |
| [`phase0_baseline_manifest.json`](phase0_baseline_manifest.json) | Phase 0 record of the original weights, architecture, preprocessing and audit results | — |
| [`baseline_original_test.json`](baseline_original_test.json) | Re-evaluation of v0 on the official test set by `evaluation/reproduce_baseline.py` (0.919625) | — |
| [`dataset_report.json`](dataset_report.json) | Data QC: file hashes, class balance, near-duplicates, split leakage checks | — |
| [`frozen/convnext_t160_degr_mixup_re_s42_v1.json`](frozen/convnext_t160_degr_mixup_re_s42_v1.json) | Frozen manifest of v1 (checkpoint hash, config, temperature, threshold), committed before test access | — |
| [`test_access_log.jsonl`](test_access_log.jsonl) | Every access of a new model to the official test set | — |
| [`final_test_convnext_t160_degr_mixup_re_s42_v1.json`](final_test_convnext_t160_degr_mixup_re_s42_v1.json) | One-shot final test: v1 and v0 on the test set, corrupted copies, external sets, OOD | — |
| [`final_test_commit.txt`](final_test_commit.txt), [`final_test_versions.txt`](final_test_versions.txt) | Commit and torch / torchvision / GPU count of the final test run | — |
| [`FINAL_RELEASE_AUDIT.md`](FINAL_RELEASE_AUDIT.md) | Audit of the v1 release package, 2026-12-15 | Polish |
| [`PRE_MERGE_AUDIT.md`](PRE_MERGE_AUDIT.md) | Independent pre-merge audit of pull request #1 | Polish |

Notes:

- `MODEL_AUDIT_REPORT.md` refers to helper scripts and raw outputs in `scripts/` and `results/` next to the report.
  Those audit artefacts were kept outside the repository and are **not** included here; the report's numbers for v0
  are reproduced by `evaluation/reproduce_baseline.py` and `evaluation/final_test.py`.
- `FINAL_RELEASE_AUDIT.md` mentions file locations in the maintainer's working storage (`release_v1/`, `weights/`).
  Those files are not part of the repository.
