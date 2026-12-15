"""Reproduce the released numbers (Phase 8).

  python -m release.reproduce_eval --model-dir <release dir with best_model.pt> --data <stl10> [--ext <external> --test]

Without --test: validation accuracy, calibration and the abstention coverage (no test access).
With --test: re-runs the frozen evaluation of evaluation/final_test.py on the official test set for the RELEASED model only,
logged as status "reproduction" in reports/test_access_log.jsonl. Use it to verify reported results, never to select models.
"""
from __future__ import annotations
import argparse, datetime, json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from datasets import stl10
from datasets.loaders import ArrayDataset
from evaluation.classification import predict, softmax, metrics
from evaluation import ood
from release.predict import Predictor


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-dir", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--ext", default=None); ap.add_argument("--test", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); a = ap.parse_args()
    pr = Predictor(a.model_dir, a.device); dev = torch.device(a.device)
    maha = ood.Mahalanobis(); maha.mu, maha.P = pr.mu, pr.P
    Xva, yva = stl10.load_split(a.data, "val")
    L, Y, F = predict(pr.model, DataLoader(ArrayDataset(Xva, yva, pr.tf), 64, num_workers=4), dev, return_features=True)
    mv = metrics(softmax(L, pr.T), Y, n_boot=1000); s = maha.score(F.astype(np.float64))
    res = {"val": {k: v for k, v in mv.items() if k not in ("confusion", "per_class")},
           "val_abstention_coverage": float((s >= pr.thr).mean())}
    if a.test:
        if not a.ext: raise SystemExit("--test needs --ext")
        from evaluation.final_test import evaluate_model, _log
        from datasets import external
        for n in ("cifar10", "caltech101", "imagewoof"): external.download(n, a.ext)
        _log({"time": datetime.datetime.utcnow().isoformat() + "Z", "manifest_id": pr.cfg["manifest_id"], "status": "reproduction"})
        res["test"] = evaluate_model(pr.model, pr.tf, dev, a.data, a.ext, pr.T, maha, pr.thr, "mahalanobis")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
